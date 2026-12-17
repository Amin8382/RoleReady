"""Build the Mission 005 draft correction release from the audited original snapshot."""
import argparse
from copy import deepcopy
from pathlib import Path
from roleready_ai.tracking import read_json, write_json, digest
from roleready_training.data import DEFAULT, validate_target, verify_dataset, write_rows

REPLACEMENTS = {
    "avoid claiming knowledge of tools not mentioned in the CV context.": "explain the proposed checks using tools available in the scenario.",
    "describe specific constraints that affect cohort accuracy without claiming the candidate previously faced them.": "describe a constraint that affects cohort accuracy and how to check its impact.",
    "outline a recovery procedure to resume consumption only after the partition state is stable.": "outline how to restart consumption after verifying that the partition state is stable.",
    "avoid claiming prior experience with tools not documented in the CV.": "explain the proposed method and identify the tools it requires.",
    "avoid requiring details of a current implementation not present in the CV.": "state which implementation details would need to be confirmed.",
    "avoid assuming the candidate has access to tools not mentioned in the CV.": "identify the resources required and offer an alternative if they are unavailable.",
    "avoid claiming authority over decisions outside the candidate's scope.": "identify which decisions require input from the responsible team.",
    "suggest adjusting the ranking threshold or expanding the candidate pool size.": "consider adjusting the ranking threshold or increasing the number of retrieved items.",
    "outline a workflow for communicating tradeoffs without requiring details of a current implementation.": "outline a workflow for communicating tradeoffs and identify any details requiring confirmation."
}

def build(audit, out):
    _, _, exclusions = verify_dataset(DEFAULT)
    rows, changes = [], []
    for row in read_json(audit)["records"]:
        original = row["target"]
        target = deepcopy(original)
        if row["draft_status"] == "rejected":
            for q in target["questions"]:
                q["reference_criteria"] = ["The answer should " + REPLACEMENTS.get(c.removeprefix("The answer should "),
                    c.removeprefix("The answer should ")) for c in q["reference_criteria"]]
            if row["record_id"] == "sft-family-02-07-entry":
                target["questions"][6].update(text="How would you choose a small sample of textile images to check whether a cluster groups similar defects?",
                    target_skill="Sampling for cluster validation",
                    reference_criteria=["The answer should sample images from several clusters and inspect representative and borderline examples."])
            changes.append(dict(record_id=row["record_id"], before=digest(original), after=digest(target),
                                reason=row["original_error"]))
        validate_target(row["input"],target,exclusions)
        rows.append(dict(record_id=row["record_id"],input=row["input"],target=target,status="pending"))
    if len(rows)!=256 or len(changes)!=8: raise ValueError("Unexpected source inventory")
    out.mkdir(parents=True,exist_ok=False)
    write_rows(out/"targets.jsonl",rows)
    write_json(out/"manifest.json",dict(source_dvc="c63535e942583a1df0b83ebb7acf5e37.dir",changes=changes,
               ready_for_training=False,human_approved_records=0,targets_sha256=digest(rows)),exclusive=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("audit",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    build(args.audit,args.output)
