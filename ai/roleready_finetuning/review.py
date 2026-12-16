"""Build a new blinded two-reviewer pack after all four arms are terminal."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from roleready_ai.question_review import export
from roleready_ai.tracking import digest, read_json, write_json
from .benchmark import plan


def export_comparison(candidate, destination):
    baseline = Path("outputs/ablation/run-001")
    config = read_json(Path("evaluation/ablation/mission004.json"))
    matrix = plan(baseline, config)
    binding = read_json(candidate / "binding.json")
    if binding["protocol"] != config:
        raise ValueError("Candidate protocol mismatch")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        view = Path(temp) / "view"
        view.mkdir()
        write_json(view / "freeze.json", {"freeze_sha256": digest(binding)}, exclusive=True)
        for row in matrix["cases"]:
            case = row["case"]
            arm = row["arm"]
            path = (baseline if arm in ("E01", "E02") else candidate) / "cases" / case["case_id"]
            result = read_json(path / "result.json")
            if result["case"] != case or not read_json(path / "tracking.json").get("run_id"):
                raise ValueError("Missing or mismatched case lineage")
            out = view / "cases" / (arm + "-" + case["case_id"])
            out.mkdir(parents=True)
            write_json(out / "result.json", {**result, "case": {**case, "arm": arm}}, exclusive=True)
        pack = Path(temp) / "pack"
        export(view, pack)
        key = read_json(pack / "PRIVATE_KEY.json")
        key["coverage"]["planned_sets"] = len(matrix["cases"])
        write_json(pack / "PRIVATE_KEY.json", key)
        pack.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_comparison(args.candidate, args.destination)
