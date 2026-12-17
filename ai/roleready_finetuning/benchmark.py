"""Materialize a read-only comparison plan from the completed ablation (run from ai/)."""
import argparse
from collections import Counter
from pathlib import Path

from roleready_ai.experiment_protocol import git
from roleready_ai.tracking import TrackingClient, digest, read_json, write_json
from roleready_ai.acquisition import file_sha256


def plan(root: Path, config: dict) -> dict:
    frozen = read_json(root / "freeze.json")
    body = dict(frozen)
    fingerprint = body.pop("freeze_sha256")
    if fingerprint != config["freeze_sha256"] or digest(body) != fingerprint:
        raise ValueError("Frozen manifest mismatch")
    summary = read_json(root / "summary.json")
    completion = read_json(root / "completion.json")
    if summary != completion["summary"] or summary["completed_sets"] != 288:
        raise ValueError("Incomplete frozen baseline")
    tracking = completion["tracking"]
    if tracking["parent_run_id"] != config["baseline_parent_run_id"]:
        raise ValueError("Unknown baseline experiment")
    cases = []
    counts = Counter()
    keys = set()
    for case in frozen["schedule"]:
        if case["condition"] == "lexical":
            continue
        directory = root / "cases" / case["case_id"]
        result = read_json(directory / "result.json")
        run = read_json(directory / "tracking.json")["run_id"]
        if result["case"] != case or run not in tracking["case_run_ids"]:
            raise ValueError("Case provenance mismatch")
        key = (case["scenario_id"], case["seed"], case["condition"])
        if key in keys:
            raise ValueError("Duplicate frozen case")
        keys.add(key)
        for arm, (model, condition) in config["arms"].items():
            if condition != case["condition"]:
                continue
            baseline = model == "baseline"
            status = result["status"] if baseline else "planned"
            counts[arm, status] += 1
            cases.append(dict(arm=arm, case=case, status=status,
                              baseline_result_sha256=file_sha256(directory / "result.json"),
                              source_request_sha256=file_sha256(directory / "attempt-01-request_started.json"),
                              mlflow_run_id=run if baseline else None))
    if any(sum(v for (a, _), v in counts.items() if a == arm) != 96 for arm in config["arms"]):
        raise ValueError("Incomplete paired design")
    if digest(cases) != config["paired_cases_sha256"]:
        raise ValueError("Paired baseline evidence differs from the recovered inventory")
    return dict(protocol=config, settings=frozen["settings"], artifacts=frozen["artifact_hashes"],
                prompt_sha256=frozen["prompt_sha256"], schema_sha256=frozen["schema_sha256"],
                counts={f"{a}/{s}": n for (a, s), n in counts.items()}, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--track", action="store_true", help="Record a preparation-only comparison inventory in local MLflow")
    args = parser.parse_args()
    report = plan(Path("outputs/ablation/run-001"), read_json(Path("evaluation/ablation/mission004.json")))
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.track:
        identity = dict(condition="comparison-plan", git_commit=git("rev-parse", "HEAD"),
                        candidate_revision=report["protocol"]["candidate_revision"],
                        freeze_sha256=report["protocol"]["freeze_sha256"],
                        dvc_lock_sha256=report["artifacts"]["dvc.lock"])
        report["mlflow_run_id"] = TrackingClient("http://127.0.0.1:5000").log(
            experiment=report["protocol"]["candidate_experiment"], key=digest([report, identity]),
            params=identity, metrics=report["counts"], artifact=report, tags={"purpose": "preparation"})
        print(report["mlflow_run_id"])
    write_json(args.out, report, exclusive=True)
    print(report["counts"])
