"""Local human review and immutable export of personalized training targets."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import sqlite3

from roleready_ai.tracking import digest, read_json, write_json
from roleready_training.data import DEFAULT, CHECKS, validate_target, verify_dataset, write_rows


def inspect(dataset):
    _, sources, exclusions = verify_dataset(dataset)
    records = []
    for source in sources:
        directory = dataset / "drafts" / source["record_id"]
        draft = read_json(directory / "record.json")
        target = draft["target"]
        if target is None:
            for path in reversed(sorted(directory.glob("*request_finished.json"))):
                try:
                    target = json.loads(read_json(path)["raw_content"])
                    if isinstance(target, dict) and "questions" in target:
                        break
                except (TypeError, ValueError):
                    pass
        flags = []
        try:
            validate_target(source, target, exclusions)
        except (TypeError, ValueError, KeyError) as exc:
            flags.append(str(exc))
        questions = (target or {}).get("questions", [])
        texts = [q["text"].casefold() for q in questions]
        for i, text in enumerate(texts):
            for j, prev in enumerate(texts[:i]):
                if SequenceMatcher(None, text, prev).ratio() >= .85:
                    flags.append(f"Inspect similar questions {j+1} and {i+1}")
        records.append(dict(record_id=source["record_id"], input=source, target=target,
                            draft_status=draft["status"], flags=flags, original_error=draft.get("error")))
    return sorted(records, key=lambda r: (r["draft_status"] != "rejected", not r["flags"], r["record_id"])), exclusions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--db", type=Path, default=Path(".runtime/mission005-review.sqlite"))
    args = p.parse_args()
    items, exclusions = inspect(DEFAULT)
    if args.audit:
        write_json(args.audit, {"records": items, "statuses": dict(Counter(r["draft_status"] for r in items)),
                                "assessment": "automated_triage_only"}, exclusive=True)
        return
    corrected = DEFAULT.parent / "personalized-corrections-v1" / "targets.jsonl"
    proposals = {r["record_id"]:r["target"] for line in corrected.read_text(encoding="utf-8").splitlines() for r in [json.loads(line)]}
    for row in items: row["target"] = proposals[row["record_id"]]
    conn = sqlite3.connect(args.db)
    conn.executescript("CREATE TABLE IF NOT EXISTS edits(id TEXT PRIMARY KEY, target TEXT);"
                       "CREATE TABLE IF NOT EXISTS votes(id TEXT, person TEXT, vote TEXT, PRIMARY KEY(id,person));")
    def target(row):
        saved = conn.execute("SELECT target FROM edits WHERE id=?", (row["record_id"],)).fetchone()
        return json.loads(saved[0]) if saved else row["target"]
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        write_rows(args.export/"targets.jsonl", [dict(record_id=r["record_id"], input=r["input"], target=target(r)) for r in items])
        votes = [json.loads(v) for v, in conn.execute("SELECT vote FROM votes ORDER BY person,id")]
        for index, person in enumerate(sorted({v["reviewer"] for v in votes}), 1):
            write_rows(args.export/f"reviewer-{index}.jsonl", [v for v in votes if v["reviewer"] == person])
        write_json(args.export/"manifest.json", dict(source_dvc="c63535e942583a1df0b83ebb7acf5e37.dir",
                   purpose="human_review_working_copy", ready_for_training=False), exclusive=True)
        return
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk
    from tkinter.scrolledtext import ScrolledText
    root = tk.Tk()
    root.title("RoleReady training sample review")
    person = simpledialog.askstring("Reviewer", "Your reviewer identity", parent=root)
    if not person or not person.strip(): return
    person = person.strip().casefold()
    selector = ttk.Combobox(root, values=[r["record_id"] for r in items], state="readonly", width=65)
    selector.pack()
    context = ScrolledText(root, height=11, wrap="word")
    context.pack(fill="x")
    editor = ScrolledText(root, height=23, wrap="word")
    editor.pack(fill="both", expand=True)
    checks = {name: tk.BooleanVar() for name in CHECKS}
    bar = ttk.Frame(root)
    bar.pack()
    for name, var in checks.items(): ttk.Checkbutton(bar,text=name,variable=var).pack(side="left")
    def show(*_):
        row = items[selector.current()]
        context.config(state="normal")
        context.delete("1.0","end")
        context.insert("1.0", json.dumps({k:row[k] for k in ("input","flags","original_error")},indent=2))
        context.config(state="disabled")
        editor.delete("1.0","end")
        editor.insert("1.0",json.dumps(target(row),indent=2,ensure_ascii=False))
        for var in checks.values(): var.set(False)
    def save(status):
        row = items[selector.current()]
        try:
            value = json.loads(editor.get("1.0","end"))
            if status == "human_approved":
                validate_target(row["input"],value,exclusions)
                if not all(v.get() for v in checks.values()): raise ValueError("Complete all six checks")
            with conn:
                if value != target(row):
                    conn.execute("DELETE FROM votes WHERE id=?", (row["record_id"],))
                    conn.execute("INSERT OR REPLACE INTO edits VALUES(?,?)",(row["record_id"],json.dumps(value)))
                vote = dict(record_id=row["record_id"], reviewer=person, reviewed_at=datetime.now(timezone.utc).isoformat(),
                            status=status, checks={k:v.get() for k,v in checks.items()},
                            approval_sha256=digest(dict(input=row["input"],target=value)))
                conn.execute("INSERT OR REPLACE INTO votes VALUES(?,?,?)",(row["record_id"],person,json.dumps(vote)))
            selector.current(min(selector.current()+1,len(items)-1))
            show()
        except Exception as exc: messagebox.showerror("Review",str(exc))
    for label, status in [("Save draft","pending"),("Reject","rejected"),("Approve reviewed target","human_approved")]:
        ttk.Button(root,text=label,command=lambda s=status:save(s)).pack(side="left")
    selector.bind("<<ComboboxSelected>>",show)
    selector.current(0)
    show()
    root.mainloop()


if __name__ == "__main__":
    main()
