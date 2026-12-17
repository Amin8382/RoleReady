"""Train an adapter from an immutable, approved release. Run from ai/."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from roleready_ai.tracking import digest, local_url, read_json, write_json
from roleready_training.data import DEFAULT, clean_messages, validate_target, verify_dataset
from .prepare import approved_release, tokenize_record


def lineage(config):
    release = Path(config["dataset"])
    manifest = approved_release(release)
    if manifest["counts"] != {"train": 192, "validation": 32, "test": 32}:
        raise ValueError("Expected the complete personalized release")
    receipts = manifest.get("review_file_sha256", [])
    if len(set(receipts)) != 2 or any(not re.fullmatch("[a-f0-9]{64}", h) for h in receipts):
        raise ValueError("Two review receipts required")
    original, scenarios, exclusions = verify_dataset(DEFAULT)
    if original["scenario_sha256"] != manifest["scenario_sha256"]:
        raise ValueError("Release uses different scenarios")
    inputs = {s["record_id"]: s for s in scenarios}
    seen_targets = {}
    for split in manifest["counts"]:
        for line in (release / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            source = inputs[row["record_id"]]
            messages = row["messages"]
            if (source["split"] != split or source["group_id"] != row["group_id"]
                    or messages[:-1] != clean_messages(source) or messages[-1]["role"] != "assistant"):
                raise ValueError("Released inputs differ from reviewed scenarios")
            target = json.loads(messages[-1]["content"])
            validate_target(source, target, exclusions)
            if digest({"input": source, "target": target}) != row["approval_sha256"]:
                raise ValueError("Approval fingerprint differs from training content")
            if seen_targets.setdefault(digest(target), split) != split:
                raise ValueError("Target leakage across splits")
    pointer = Path(str(release) + ".dvc")
    committed = subprocess.check_output(["git", "show", "HEAD:ai/" + pointer.as_posix()])
    pointer_text = pointer.read_text().splitlines()
    if committed.decode().splitlines() != pointer_text:
        raise ValueError("DVC release pointer differs from Git")
    dvc = Path(".runtime/dvc-env/Scripts/dvc.exe").resolve()
    if json.loads(subprocess.check_output([str(dvc), "status", "--json", str(pointer)])):
        raise ValueError("Working release differs from DVC")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return manifest, dict(git_commit=commit, dataset_manifest=digest(manifest),
                          dvc_pointer="\n".join(pointer_text), config_sha256=digest(config))


def train(config, output, resume):
    manifest, identity = lineage(config)
    local_url(config["tracking_uri"])
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed)

    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and (resume.resolve().parent != output.resolve() or not (resume / "trainer_state.json").is_file()
                   or (output / "adapter").exists() or read_json(output / "lineage.json") != identity):
        raise ValueError("Checkpoint and lineage must match unfinished run")
    output.mkdir(parents=True, exist_ok=bool(resume))
    if not resume:
        write_json(output / "lineage.json", identity, exclusive=True)
    set_seed(config["seed"])
    mlflow.set_tracking_uri(config["tracking_uri"])
    mlflow.set_experiment(config["experiment"])
    with mlflow.start_run() as run:
        mlflow.log_params({**config, **identity, "quantization": "NF4 double quant BF16",
                           "checkpoint": str(resume or ""), "device": torch.cuda.get_device_name(0)})
        mlflow.log_dict(manifest, "dataset-manifest.json")
        source = dict(revision=config["revision"], local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(config["model"], **source)
        partitions = {}
        for split in ("train", "validation"):
            rows = (Path(config["dataset"]) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            partitions[split] = Dataset.from_list([tokenize_record(json.loads(r), tokenizer,
                                                     max_length=config["max_length"]) for r in rows])
        torch.cuda.reset_peak_memory_stats()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForImageTextToText.from_pretrained(config["model"], **source, device_map={"": 0},
                                               quantization_config=quant, dtype=torch.bfloat16)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        modules = [name for name, _ in model.named_modules() if re.fullmatch(config["target_modules"], name)]
        if not modules or any(".language_model.layers." not in "." + name for name in modules):
            raise ValueError("Expected language-only adapter modules")
        model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=config["alpha"],
                               lora_dropout=config["dropout"], target_modules=modules, task_type="CAUSAL_LM"))
        mlflow.log_dict(dict(modules=modules), "lora-modules.json")

        class Metrics(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                values = {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))}
                values["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                values["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
                mlflow.log_metrics(values, step=state.global_step)

        args = TrainingArguments(output_dir=str(output), learning_rate=config["learning_rate"],
                                 num_train_epochs=config["epochs"], seed=config["seed"], bf16=True,
                                 per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
                                 gradient_checkpointing=True, gradient_accumulation_steps=config["accumulation"],
                                 eval_strategy="epoch", logging_steps=1, save_steps=config["checkpoint_steps"],
                                 prediction_loss_only=True, report_to="none")
        trainer = Trainer(model=model, args=args, train_dataset=partitions["train"],
                          eval_dataset=partitions["validation"], callbacks=[Metrics()],
                          data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100))
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        adapter = output / "adapter"
        model.save_pretrained(adapter)
        tokenizer.save_pretrained(adapter)
        write_json(adapter / "lineage.json", {**identity, "model": config["model"],
                   "revision": config["revision"], "mlflow_run_id": run.info.run_id}, exclusive=True)
        mlflow.log_artifacts(str(adapter), artifact_path="adapter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("finetuning/mission004.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    train(read_json(args.config), args.output, args.resume)
