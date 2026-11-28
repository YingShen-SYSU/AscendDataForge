import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validate_prediction_set import main as validate_main, row_id


class EvaluationHelpers(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.annotation = {
            "video_path": "video.mp4",
            "question": "What happens?",
            "answer": "The person opens the door.",
            "options": [],
        }
        self.manifest = self.root / "manifest.jsonl"
        self.manifest.write_text(json.dumps(self.annotation) + "\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def prediction_path(self, text="A person opens the door.", identifier=None):
        path = self.root / f"prediction-{len(list(self.root.glob('prediction-*')))}.jsonl"
        row = {
            "id": identifier or row_id(self.annotation),
            "question": self.annotation["question"],
            "prediction": text,
            "reference_answer": self.annotation["answer"],
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return path

    def invoke(self, function, *arguments):
        original = sys.argv
        try:
            sys.argv = ["test", *map(str, arguments)]
            return function()
        finally:
            sys.argv = original

    def test_prediction_validation_passes_and_is_create_only(self):
        prediction = self.prediction_path()
        output = self.root / "validation.json"
        args = ("--annotations", self.manifest, "--predictions", prediction, "--route", "base", "--output", output)
        self.invoke(validate_main, *args)
        self.assertEqual(json.loads(output.read_text())["status"], "passed")
        with self.assertRaises(FileExistsError):
            self.invoke(validate_main, *args)

    def test_prediction_validation_rejects_wrong_id(self):
        prediction = self.prediction_path(identifier="wrong")
        output = self.root / "invalid.json"
        with self.assertRaises(SystemExit):
            self.invoke(validate_main, "--annotations", self.manifest, "--predictions", prediction, "--route", "base", "--output", output)
        self.assertEqual(json.loads(output.read_text())["status"], "failed")

if __name__ == "__main__":
    unittest.main()
