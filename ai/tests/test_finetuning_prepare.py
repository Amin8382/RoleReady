from pathlib import Path
import pytest
from roleready_ai.tracking import read_json
from roleready_finetuning.prepare import readiness, tokenize_record, approved_release


def test_default_configuration_cannot_authorize_training(tmp_path):
    ai = Path(__file__).resolve().parents[1]
    report = readiness(read_json(ai / "finetuning/pilot.json"), working_directory=tmp_path)
    assert not report["ready_for_training"] and report["training_started"] is False
    assert any("selection" in s for s in report["blockers"])
    assert any("dataset" in s for s in report["blockers"])


def test_completion_mask_preserves_target_and_never_truncates():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [1, 2] if len(messages) == 2 else [1, 2, 3, 4, 5]
    row = {"messages": [{"role": r, "content": "authored fixture"} for r in ["system", "user", "assistant"]]}
    result = tokenize_record(row, Tokenizer(), max_length=5)
    assert result["labels"] == [-100, -100, 3, 4, 5]
    with pytest.raises(ValueError, match="truncate"):
        tokenize_record(row, Tokenizer(), max_length=4)
    class Wrong(Tokenizer):
        def apply_chat_template(self, messages, **kwargs): return [9, 2] if len(messages)==2 else [1, 2, 3]
    with pytest.raises(ValueError, match="prefix"):
        tokenize_record(row, Wrong(), max_length=10)


def test_missing_or_unapproved_release_fails_closed(tmp_path):
    with pytest.raises(OSError): approved_release(tmp_path)
    (tmp_path / "manifest.json").write_text('{"ready_for_training":false}')
    with pytest.raises(ValueError, match="Human-approved"): approved_release(tmp_path)
