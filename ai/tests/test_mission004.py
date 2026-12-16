import json
from pathlib import Path
import pytest

from roleready_finetuning.benchmark import plan
from roleready_finetuning.train import train


def test_freeze_tampering_blocks_plan(tmp_path):
    (tmp_path / "freeze.json").write_text(json.dumps({"freeze_sha256": "altered"}))
    with pytest.raises(ValueError, match="Frozen manifest"):
        plan(tmp_path, {"freeze_sha256": "altered"})


def test_unapproved_dataset_blocks_before_mlflow_or_gpu(tmp_path):
    (tmp_path / "manifest.json").write_text('{"ready_for_training": false}')
    output = tmp_path / "training"
    with pytest.raises(ValueError, match="Human-approved"):
        train({"dataset": str(tmp_path)}, output, None)
    assert not output.exists()


def test_planned_arms_are_paired():
    ai = Path(__file__).resolve().parents[1]
    config = json.loads((ai / "evaluation/ablation/mission004.json").read_text())
    assert config["arms"] == {"E01": ["baseline", "none"], "E02": ["baseline", "bge-faiss"],
                              "E03": ["candidate", "none"], "E04": ["candidate", "bge-faiss"]}


def test_candidate_rejects_wrong_checkpoint_before_serving(tmp_path):
    from roleready_finetuning.candidate import run
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"source": "other", "revision": "other"}))
    with pytest.raises(ValueError, match="revision"):
        run(receipt, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_two_reviewers_cannot_be_the_same_person(tmp_path, monkeypatch):
    from roleready_finetuning import ratings

    case = {"arm": "E01", "scenario_id": "a", "seed": 17}
    mapping = {str(i): {"blind": {"case": case}} for i in (1, 2)}
    (tmp_path / "PRIVATE_KEY.json").write_text(json.dumps({"reviewers": mapping}))
    def import_fixture(*args, **kwargs):
        return {"approved": [{"blind_id": "blind", "rating": 3, "dimension": "relevance",
                              "reviewer": "Same Person"}]}
    monkeypatch.setattr(ratings, "import_reviews", import_fixture)
    with pytest.raises(ValueError, match="distinct"):
        ratings.analyze(tmp_path, [tmp_path, tmp_path])
