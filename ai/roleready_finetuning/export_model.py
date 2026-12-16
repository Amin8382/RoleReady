"""Merge a trained adapter with its pinned full-precision parent on CPU."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from roleready_ai.tracking import read_json


def export_model(adapter, output):
    import mlflow
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    receipt = read_json(adapter / "lineage.json")
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "merged"
        base = AutoModelForImageTextToText.from_pretrained(receipt["model"], revision=receipt["revision"],
                            local_files_only=True, dtype=torch.bfloat16, device_map={"": "cpu"})
        merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload(safe_merge=True)
        merged.save_pretrained(stage)
        AutoTokenizer.from_pretrained(adapter, local_files_only=True).save_pretrained(stage)
        (stage / "lineage.json").write_bytes((adapter / "lineage.json").read_bytes())
        mlflow.MlflowClient().log_artifacts(receipt["mlflow_run_id"], str(stage), artifact_path="merged-model")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_model(args.adapter, args.output)
