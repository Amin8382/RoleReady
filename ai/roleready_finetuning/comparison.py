"""Summarize the four arms using recorded MLflow metrics and versioned case IDs."""
from pathlib import Path
import argparse
import sqlite3
from statistics import median
from roleready_ai.tracking import digest, read_json, write_json
from roleready_ai.experiment_protocol import git
from .benchmark import plan
from .paired import summarize


def compare(out, candidate):
    import mlflow
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    protocol=read_json(Path("evaluation/ablation/mission004.json"))
    inventory=plan(Path("outputs/ablation/run-001"),protocol)
    bindings=read_json(candidate/"binding.json")
    db=sqlite3.connect("file:.runtime/mlflow/mlflow.db?mode=ro",uri=True)
    cases=[]
    for row in inventory["cases"]:
        case=row["case"]
        arm=row["arm"]
        rid=row["mlflow_run_id"] or read_json(candidate/"cases"/case["case_id"]/"tracking.json")["run_id"]
        if db.execute("SELECT status FROM runs WHERE run_uuid=?",(rid,)).fetchone()!=("FINISHED",):
            raise ValueError("Expected finished MLflow case "+rid)
        metrics=dict(db.execute("SELECT key,value FROM latest_metrics WHERE run_uuid=?",(rid,)))
        directory = Path("outputs/ablation/run-001") if arm in ("E01","E02") else candidate
        result = read_json(directory/"cases"/case["case_id"]/"result.json")
        if metrics["structural_pass"] != int(result["status"]=="structural_pass"):
            raise ValueError("MLflow and result disagree: "+rid)
        cases.append(dict(arm=arm,case=case,run_id=rid,metrics=metrics,error=result.get("error")))
    db.close()
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for arm in protocol["arms"]:
        cells=[c["metrics"] for c in cases if c["arm"]==arm]
        passed=sum(c["structural_pass"] for c in cells)
        timed=[c for c in cells if "output_tokens" in c and c.get("http_latency_ms",0)>0]
        vram=[c["sampled_device_peak_mib"] for c in cells if "sampled_device_peak_mib" in c]
        latency=[c["pipeline_latency_ms"] for c in cells if "pipeline_latency_ms" in c]
        rows.append(dict(arm=arm,cases=len(cells),passed=int(passed),structural_success_rate=passed/len(cells),
                         failure_rate=1-passed/len(cells),retry_case_rate=sum(c.get("retries",0)>0 for c in cells)/len(cells),
                         median_pipeline_s=median(latency)/1000,output_tokens_per_http_second=
                         sum(c["output_tokens"] for c in timed)*1000/sum(c["http_latency_ms"] for c in timed),
                         throughput_coverage=len(timed),peak_device_mib=max(vram,default=None),peak_coverage=len(vram)))
    write_json(out/"comparison.json",dict(rows=rows,cases=cases,**summarize(cases),quality_metrics={name:None for name in
        ("relevance","personalization","correctness","difficulty","diversity","unsupported_assumptions","grounding")}),exclusive=True)
    fig,axs=plt.subplots(1,3,figsize=(10,3.7),layout="constrained")
    for ax,key,title in zip(axs,["structural_success_rate","median_pipeline_s","output_tokens_per_http_second"],
                           ["Structural success (%)","Median pipeline latency (s)","Output tokens / HTTP second"]):
        vals=[r[key]*(100 if key=="structural_success_rate" else 1) for r in rows]
        bars=ax.bar(list(protocol["arms"]),vals,color=["#275777","#275777","#ac523a","#ac523a"])
        ax.bar_label(bars,fmt="%.1f",padding=2)
        ax.set_ylim(0,max(vals)*1.17)
        ax.set_title(title,fontsize=10)
    fig.savefig(out/"comparison.png",dpi=180)
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("roleready-mission005-comparison")
    with mlflow.start_run(run_name="four-arm-summary") as run:
        mlflow.log_params(dict(git_commit=git("rev-parse","HEAD"),dvc_lock_sha256=bindings["dvc_lock_sha256"],
                freeze_sha256=protocol["freeze_sha256"],candidate_digest=bindings["served_digest"],
                candidate_revision=protocol["candidate_revision"],quality_review="pending"))
        for r in rows: mlflow.log_metrics({r["arm"]+"."+k:v for k,v in r.items() if isinstance(v,(int,float))})
        mlflow.log_artifacts(str(out))
        write_json(out/"tracking.json",dict(run_id=run.info.run_id),exclusive=True)
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--candidate",type=Path,default=Path("outputs/mission005/heldout-001"))
    args=p.parse_args()
    compare(args.output,args.candidate)
