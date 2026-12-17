"""Run only new candidate cells against a locally provisioned, digest-pinned Ollama model."""
import argparse
from dataclasses import asdict
from pathlib import Path
import subprocess
import threading
import time

from roleready_ai.ablation import RequestJournal, request_metrics
from roleready_ai.acquisition import file_sha256

from roleready_ai.experiment_protocol import ASSETS, CORPUS, INDEX, ROOT, git, scenarios
from roleready_ai.generation import generate_questions
from roleready_ai.indexing import cached_encoder
from roleready_ai.model import OpenAICompatibleQwen
from roleready_ai.qwen_demo import RecordedRetriever, local_api
from roleready_ai.retrieval import BGEFaissRetriever, BGE_REVISION, EmptyRetriever
from roleready_ai.tracking import TrackingClient, digest, read_json, write_json
from .benchmark import plan


def sample_memory(stop, samples):
    while not stop.is_set():
        result = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip().isdigit():
            samples.append(int(result.stdout.strip()))
        stop.wait(.2)


def run(receipt, output, *, development=False):
    baseline = Path("outputs/ablation/run-001")
    protocol = read_json(Path("evaluation/ablation/mission004.json"))
    conversion = read_json(receipt)
    if (conversion["source"], conversion["revision"]) != (protocol["candidate"], protocol["candidate_revision"]):
        raise ValueError("Candidate revision mismatch")
    model, served_digest = conversion["model"], conversion["digest"]
    matrix = plan(baseline, protocol)
    frozen = read_json(baseline / "freeze.json")
    for path, expected in frozen["artifact_hashes"].items():
        if file_sha256(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    origin = "http://127.0.0.1:11434"
    tags = local_api(origin, "/api/tags")["models"]
    if not any(m["name"] == model and m["digest"] == served_digest for m in tags):
        raise ValueError("Candidate model/digest absent")
    show = local_api(origin, "/api/show", {"model": model})
    if show["details"]["family"] != "qwen3" or show["details"]["quantization_level"] != "Q4_K_M":
        raise ValueError("Expected Qwen3 Q4_K_M conversion")
    settings = frozen["settings"]
    parameters = dict(line.split(None, 1) for line in show["parameters"].splitlines() if line.strip())
    for field, key in (("num_ctx", "num_ctx"), ("top_k", "serving_top_k"), ("num_predict", "max_tokens"),
                       ("temperature", "temperature"), ("top_p", "top_p"), ("presence_penalty", "presence_penalty")):
        if float(parameters.get(field, "nan")) != settings[key]:
            raise ValueError(f"Serving parameter mismatch: {field}")
    if output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError("Frozen experiment directory")
    binding = dict(development=development, conversion=conversion, protocol=protocol, settings=settings, model=model, served_digest=served_digest,
                   ollama_version=local_api(origin, "/api/version")["version"], template_sha256=digest(show["template"]), artifacts=matrix["artifacts"],
                   git_commit=git("rev-parse", "HEAD"), dvc_lock_sha256=matrix["artifacts"]["dvc.lock"])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "runner.lock"
    with lock.open("x"):
        pass
    try:
        bound = output / "binding.json"
        if bound.exists() and read_json(bound) != binding:
            raise ValueError("Changed candidate experiment identity")
        if not bound.exists():
            write_json(bound, binding, exclusive=True)
        client = TrackingClient("http://127.0.0.1:5000")
        engines = {"none": EmptyRetriever()}
        if development:
            inputs = {"dev-m004": dict(cv_text="I built a synthetic archive catalogue and checked item IDs for duplicates.",
                      job_description="The catalogue analyst role requires documenting duplicate checks and explaining exceptions.",
                      target_role="Data Analyst", experience_level="entry")}
            rows = [dict(arm="development", source_request_sha256=None,
                         case=dict(case_id="dev-m004-17-none", scenario_id="dev-m004", seed=17, condition="none"))]
        else:
            encoder, _ = cached_encoder("cpu")
            engines["bge-faiss"] = BGEFaissRetriever.load(INDEX, embedding_model=encoder,
                                expected_corpus_sha256=file_sha256(CORPUS), expected_model_revision=BGE_REVISION)
            inputs = {s["scenario_id"]: s for s in scenarios(ASSETS / "scenarios.json")}
            rows = [row for row in matrix["cases"] if row["arm"] in ("E03", "E04")]
        for row in rows:
            case = row["case"]
            directory = output / "cases" / case["case_id"]
            if (directory / "tracking.json").exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            params = {**settings, "model_digest": served_digest, **case, "arm": row["arm"], "model": model, "served_digest": served_digest,
                      "hf_revision": protocol["candidate_revision"], "git_commit": binding["git_commit"],
                      "dvc_lock_sha256": binding["dvc_lock_sha256"], "ollama_version": binding["ollama_version"],
                      "baseline_request_sha256": row["source_request_sha256"]}
            key = digest([binding, case])
            path = directory / "result.json"
            if not path.exists():
                client.log(experiment=protocol["candidate_experiment"], key=key, params=params,
                           metrics={}, artifact=binding, status="RUNNING")
                journal = RequestJournal(directory)
                source = inputs[case["scenario_id"]]
                retriever = RecordedRetriever(engines[case["condition"]])
                expected = None if development else read_json(baseline / "cases" / case["case_id"] / "attempt-01-request_started.json")["payload"]
                def record(event):
                    if expected is not None and event["event"] == "request_started" and journal.count == 0:
                        if event["payload"] != {**expected, "model": model}:
                            raise RuntimeError("First request differs from frozen paired case")
                    journal(event)
                engine = OpenAICompatibleQwen(base_url=origin + "/v1", model=model, api_key="", timeout=600,
                         reasoning_effort="none", max_tokens=4096, seed=case["seed"], top_p=.95,
                         presence_penalty=1.5, request_recorder=record)
                result = dict(case=case, provenance=binding, arm=row["arm"], status="interrupted", quality_metrics=None, review_status="pending")
                if not list(directory.glob("attempt-*-request_started.json")):
                    stop, samples = threading.Event(), []
                    sampler = threading.Thread(target=sample_memory, args=(stop, samples))
                    sampler.start()
                    start = time.perf_counter()
                    try:
                        generation = generate_questions(model=engine, retriever=retriever, cv_text=source["cv_text"],
                            job_description=source["job_description"], role=source["target_role"],
                            experience_level=source["experience_level"], k=5 if case["condition"] != "none" else 0)
                        result.update(status="structural_pass", generation=asdict(generation))
                    except Exception as exc:
                        result.update(status="error", error=str(exc))
                    finally:
                        elapsed = time.perf_counter() - start
                        stop.set()
                        sampler.join()
                    metrics = request_metrics(journal.events)
                    if metrics["output_tokens"] is not None and metrics["http_latency_ms"]:
                        metrics["output_tokens_per_http_second"] = 1000 * metrics["output_tokens"] / metrics["http_latency_ms"]
                    result.update(metrics={**metrics, "pipeline_latency_ms": 1000 * elapsed,
                                  "sampled_device_peak_mib": max(samples, default=None)},
                                  retrieved_sources=[h.as_prompt_record() for h in retriever.hits])
                else:
                    events = [read_json(p) for p in sorted(directory.glob("attempt-*.json"))]
                    result["metrics"] = request_metrics(events)
                write_json(path, result, exclusive=True)
            result = read_json(path)
            run_id = client.log(experiment=protocol["candidate_experiment"], key=key, params=params,
                    metrics={**result.get("metrics", {}), "structural_pass": int(result["status"] == "structural_pass")},
                    artifact=result, tags={"inference_status": result["status"]})
            write_json(directory / "tracking.json", {"run_id": run_id}, exclusive=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.receipt, args.output, development=args.development)
