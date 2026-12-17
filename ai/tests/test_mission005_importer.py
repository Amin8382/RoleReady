import json
from unittest.mock import Mock
import pytest
from roleready_finetuning import provision_candidate as importer


def test_gguf_import_receipt(monkeypatch,tmp_path):
    snap=tmp_path/"snapshot"
    snap.mkdir()
    for name in ("config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja","shard"):
        (snap/name).write_text("fixture")
    (snap/"model.safetensors.index.json").write_text('{"weight_map":{"a":"shard"}}')
    gguf=tmp_path/"model.gguf"
    gguf.write_bytes(b"test fixture")
    tag="roleready-ash-fixture:8k"
    monkeypatch.setattr(importer,"snapshot_download",lambda *args,**kw:snap)
    monkeypatch.setattr(importer,"read_json",lambda p: json.loads(p.read_text()) if p.parent==snap else
            dict(candidate="fixture",candidate_revision="rev",weight_sha256={"shard":importer.file_sha256(snap/"shard")}))
    monkeypatch.setattr(importer,"local_api",Mock(side_effect=[{"models":[]},{"models":[{"name":tag,"digest":"served"}]}]))
    def create(args,check):
        from pathlib import Path
        assert "--quantize" not in args and gguf.resolve().as_posix() in Path(args[-1]).read_text()
    monkeypatch.setattr(importer.subprocess,"run",create)
    receipt=tmp_path/"receipt.json"
    importer.provision(tag,receipt,gguf)
    actual=json.loads(receipt.read_text())
    assert actual["gguf_sha256"]==importer.file_sha256(gguf) and actual["digest"]=="served"
    with pytest.raises(FileExistsError): importer.provision(tag,receipt,gguf)
