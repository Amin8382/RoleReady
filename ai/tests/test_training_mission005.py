from pathlib import Path
from unittest.mock import patch
import json

import pytest
from roleready_finetuning.corrections import REPLACEMENTS, build
from roleready_ai.generation import validate_reference_criteria


def test_proposed_criteria_preserve_prospective_form():
    for old, new in REPLACEMENTS.items():
        with pytest.raises(ValueError):
            validate_reference_criteria(["The answer should " + old])
        validate_reference_criteria(["The answer should " + new])


def test_incomplete_audit_cannot_export_training_data(tmp_path):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"records": []}))
    destination = tmp_path / "release"
    with patch("roleready_finetuning.corrections.verify_dataset", return_value=({}, [], {})):
        with pytest.raises(ValueError, match="inventory"):
            build(audit, destination)
    assert not destination.exists()
