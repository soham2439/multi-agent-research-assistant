"""Verify the bundled adapter, its training inputs and the saved prediction counts."""

import hashlib
import json
import unittest
from pathlib import Path

from .task import examples, score

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "evaluation"
ADAPTER = ROOT / "training" / "adapter"


class CheckpointTests(unittest.TestCase):
    def test_weights_match_training_run(self):
        run = json.loads((REPORTS / "run.json").read_text(encoding="utf-8"))
        config = json.loads((ADAPTER / "adapter_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["base_model_name_or_path"], run["base"])
        self.assertEqual(config["r"], 8)
        binary = (ADAPTER / "adapter_model.safetensors").read_bytes()
        self.assertEqual(
            hashlib.sha256(binary).hexdigest(),
            "ea6074657a218ae0aa9f2d1c11b69d330d853bd75d97aadb2e33197b209f83b3",
        )
        data = json.dumps(list(examples("train")), sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest(), run["training_data_sha256"])

    def test_predictions_against_current_holdout(self):
        fixtures = list(examples("test"))
        for name in ("baseline", "evaluation"):
            report = json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(report["adapter"], name == "evaluation")
            self.assertEqual(report["count"], len(fixtures))
            for fixture, item in zip(fixtures, report["predictions"], strict=True):
                self.assertEqual(item["input"], fixture[1]["content"])
                for key, value in score(item["prediction"], fixture).items():
                    self.assertEqual(value, item["checks"][key])
            for key, passed in report["passing"].items():
                self.assertEqual(passed, sum(p["checks"][key] for p in report["predictions"]))
