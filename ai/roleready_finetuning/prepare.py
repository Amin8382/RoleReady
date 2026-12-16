"""No-download readiness checks and completion-masked tokenization.

The separate training entry point requires the approved, DVC-versioned release.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from roleready_ai.tracking import read_json, write_json, digest, TrackingClient, local_url


def approved_release(path: Path) -> dict:
    manifest = read_json(path / "manifest.json")
    if manifest.get("ready_for_training") is not True or manifest.get("purpose") != "question_generation_not_answer_scoring":
        raise ValueError("Human-approved personalized SFT release required")
    ids, groups = set(), {}
    for split, expected in manifest["counts"].items():
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown supervised partition")
        file = path / f"{split}.jsonl"
        if sha256(file.read_bytes()).hexdigest() != manifest["files_sha256"][split]:
            raise ValueError("Approved dataset checksum mismatch")
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != expected or not rows:
            raise ValueError("Missing approved partition records")
        for row in rows:
            if row["record_id"] in ids or row["split"] != split or not row.get("approval_sha256"):
                raise ValueError("Duplicate, unapproved or cross-partition example")
            ids.add(row["record_id"])
            groups.setdefault(row["group_id"], set()).add(split)
    if set(manifest["counts"]) != {"train", "validation", "test"} or any(len(v) != 1 for v in groups.values()):
        raise ValueError("Missing partition or project-family leakage")
    return manifest


def tokenize_record(row: dict, tokenizer, *, max_length: int) -> dict:
    """Mask the complete prompt; reject truncation instead of losing questions."""
    messages = row["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected one personalized prompt and one reviewed completion")
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=False, enable_thinking=False)
    if not isinstance(prefix, list) or not isinstance(full, list) or full[:len(prefix)] != prefix:
        raise ValueError("Chat-template prefix mismatch; completion masking is not verified for this model")
    if len(full) > max_length or len(full) <= len(prefix):
        raise ValueError("Overlength/empty target: do not silently truncate a seven-question example")
    return {"input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prefix) + full[len(prefix):]}


def readiness(config: dict, *, working_directory: Path) -> dict:
    blockers = []
    model = config.get("selected_model")
    if not model or not config.get("selection_approved"):
        blockers.append("Model selection has not been approved")
    if model and not re.fullmatch(r"[a-f0-9]{40}", model.get("revision", "")):
        blockers.append("Exact model source revision required")
    if not config.get("license_verified"):
        blockers.append("Model and source-data license eligibility not verified")
    try:
        manifest = approved_release(working_directory / config["dataset_release"])
    except (OSError, ValueError, KeyError) as exc:
        manifest = None
        blockers.append("Approved dataset release unavailable or invalid: " + str(exc))
    model_path = config.get("local_model_path")
    if not model_path or not Path(model_path).is_dir():
        blockers.append("Training-compatible local weights/tokenizer not provisioned; GGUF serving weights are not the training checkpoint")
    if not config.get("target_modules"):
        blockers.append("Architecture-specific language-only LoRA modules not verified")
    if not config.get("runtime_backward_smoke_passed"):
        blockers.append("Isolated training runtime and measured backward-pass VRAM fit not verified")
    if not config.get("training_authorized"):
        blockers.append("Training launch not authorized")
    local_url(config["tracking_uri"])
    return {"config_sha256": digest(config), "ready_for_training": not blockers, "blockers": blockers,
            "approved_dataset": manifest, "training_started": False,
            "memory_estimate_status": "planning_only_not_a_measured_12GB_fit"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("finetuning/pilot.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    report = readiness(config, working_directory=Path.cwd())
    write_json(args.out, report, exclusive=True)
    if args.log_mlflow:
        report["mlflow_run_id"] = TrackingClient(config["tracking_uri"]).log(
            experiment=config["mlflow_experiment"], key=digest(report), params={"config_sha256": report["config_sha256"],
            "condition": "preparation-only"}, metrics={"blockers": len(report["blockers"])},
            artifact=report, tags={"training_started": "false", "readiness": "blocked" if report["blockers"] else "ready"})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
