"""Import a previously provisioned pinned HF snapshot into a fresh local Ollama tag."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from roleready_ai.acquisition import file_sha256
from roleready_ai.qwen_demo import local_api
from roleready_ai.tracking import read_json, write_json


def provision(tag, receipt, gguf):
    config = read_json(Path("evaluation/ablation/mission004.json"))
    if not re.fullmatch(r"roleready-ash-[a-z0-9-]+:[a-z0-9-]+", tag):
        raise ValueError("Use a new roleready-ash- tag")
    origin = "http://127.0.0.1:11434"
    if receipt.exists() or any(m["name"] == tag for m in local_api(origin, "/api/tags")["models"]):
        raise FileExistsError("Tag or provenance receipt already exists")
    snapshot = Path(snapshot_download(config["candidate"], revision=config["candidate_revision"],
                                      local_files_only=True))
    index = read_json(snapshot / "model.safetensors.index.json")
    required = set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "tokenizer_config.json",
                                                     "chat_template.jinja", "model.safetensors.index.json"}
    files = {name: file_sha256(snapshot / name) for name in sorted(required)}
    if any(files[name] != checksum for name, checksum in config["weight_sha256"].items()):
        raise ValueError("Weight shard differs from pinned Hugging Face LFS metadata")
    with TemporaryDirectory() as temp:
        modelfile = Path(temp) / "Modelfile"
        settings = ["temperature 0.2", "top_p 0.95", "top_k 20", "presence_penalty 1.5",
                    "num_ctx 8192", "num_predict 4096"]
        modelfile.write_text(f'FROM "{gguf.resolve().as_posix()}"\n' + "".join("PARAMETER " + s + "\n" for s in settings))
        subprocess.run(["ollama", "create", tag, "-f", str(modelfile)], check=True)
    model = next(m for m in local_api(origin, "/api/tags")["models"] if m["name"] == tag)
    write_json(receipt, dict(model=tag, digest=model["digest"], source=config["candidate"],
               revision=config["candidate_revision"], files=files, gguf_sha256=file_sha256(gguf)), exclusive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    args = parser.parse_args()
    provision(args.tag, args.receipt, args.gguf)
