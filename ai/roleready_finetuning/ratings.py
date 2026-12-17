"""Aggregate completed independent reviews by scenario and link the report to MLflow."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from roleready_ai.experiment_protocol import ASSETS, git, scenarios
from roleready_ai.question_review import import_reviews, paired_bootstrap
from roleready_ai.tracking import TrackingClient, digest, read_json, write_json


def analyze(pack, reviewer_dirs):
    key = read_json(pack / "PRIVATE_KEY.json")
    roles = {s["scenario_id"]: s["target_role"] for s in scenarios(ASSETS / "scenarios.json")}
    ratings = defaultdict(list)
    identities = []
    for i, directory in enumerate(reviewer_dirs, start=1):
        names = set()
        for sheet in ("core.csv", "grounding.csv"):
            imported = import_reviews(pack, directory / sheet, reviewer_number=i)
            for row in imported["approved"]:
                names.add(row["reviewer"].strip().casefold())
                case = key["reviewers"][str(i)][row["blind_id"]]["case"]
                if row["rating"] is not None:
                    ratings[case["arm"], row["dimension"], case["scenario_id"], case["seed"], i].append(row["rating"])
        if len(names) != 1 or names in identities:
            raise ValueError("Two distinct human reviewers required")
        identities.append(names)
    means = defaultdict(dict)
    for arm, dimension, scenario, _, _ in ratings:
        cells = [ratings.get((arm, dimension, scenario, seed, reviewer), [])
                 for seed in (17, 29, 43) for reviewer in (1, 2)]
        expected = 1 if dimension == "diversity" else 7
        if all(len(cell) == expected for cell in cells):
            means[arm, dimension][scenario] = mean(mean(cell) for cell in cells)
    summaries = {f"{a}/{d}": dict(mean=mean(values.values()), complete_scenarios=len(values))
                 for (a, d), values in means.items() if values}
    pairs = {}
    for after, before in (("E03", "E01"), ("E04", "E02"), ("E02", "E01"), ("E04", "E03")):
        left, right = means[after, "relevance"], means[before, "relevance"]
        rows = [dict(role=roles[s], difference=left[s]-right[s]) for s in sorted(left.keys() & right.keys())]
        stats = paired_bootstrap(rows) if len(rows) >= 30 else {}
        pairs[f"{after}-{before}"] = dict(paired_scenarios=len(rows), difference=stats.get("difference"),
                                         nominal_ci95=stats.get("ci95"))
    return dict(coverage=key["coverage"], summaries=summaries, relevance_contrasts=pairs,
                freeze_sha256=key["freeze_sha256"], status="human_reviews_imported")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("reviewers", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.pack, args.reviewers)
    metrics = {name: values["mean"] for name, values in report["summaries"].items()}
    report["mlflow_run_id"] = TrackingClient("http://127.0.0.1:5000").log(
        experiment="roleready-mission004", key=digest(report), params=dict(condition="blinded-review",
        git_commit=git("rev-parse", "HEAD"), freeze_sha256=report["freeze_sha256"],
        dvc_lock_sha256=read_json(Path("outputs/ablation/run-001/freeze.json"))["artifact_hashes"]["dvc.lock"]),
        metrics=metrics, artifact=report)
    write_json(args.out, report, exclusive=True)
