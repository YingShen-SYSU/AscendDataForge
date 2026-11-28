import json
import sys
import tempfile
import unittest
from pathlib import Path


from judge_videoespresso_semantic_api import (
    PROTOCOL,
    api_endpoint,
    build_jobs,
    build_messages,
    canonical_bytes,
    row_id,
    sha_file,
    summarize,
    verdict,
)
from validate_semantic_api_independent import main as validate_main


class SemanticApiContracts(unittest.TestCase):
    @staticmethod
    def invoke(function, *arguments):
        original = sys.argv
        try:
            sys.argv = ["test", *map(str, arguments)]
            return function()
        finally:
            sys.argv = original

    def test_api_endpoint_accepts_root_or_full_endpoint(self):
        expected = "https://api.example.com/v1/chat/completions"
        self.assertEqual(api_endpoint("https://api.example.com/v1"), expected)
        self.assertEqual(api_endpoint(expected), expected)

    def test_multimodal_message_contains_all_frames_and_blinded_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = []
            for index in range(2):
                path = root / f"frame-{index}.jpg"
                path.write_bytes(b"test-image-" + bytes([index]))
                frames.append(str(path))
            job = {
                "judgment_id": "J-blinded",
                "question": "What happens?",
                "prediction": "A person opens a door.",
                "image_paths": frames,
                "candidates": [
                    {"candidate_id": f"C{index}", "text": f"candidate {index}"}
                    for index in range(4)
                ],
            }
            messages = build_messages(job)
            content = messages[1]["content"]
            images = [item for item in content if item["type"] == "image_url"]
            self.assertEqual(len(images), 2)
            self.assertTrue(all(item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in images))
            prompt = content[0]["text"]
            self.assertIn("J-blinded", prompt)
            self.assertIn("C0", prompt)
            self.assertNotIn("base", prompt.lower())
            self.assertNotIn("route_a", prompt.lower())

    def test_independent_validator_recomputes_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = root / "frame.jpg"
            frame.write_bytes(b"synthetic-image")
            annotation = {
                "video_path": "video.mp4",
                "question": "What does the person do?",
                "answer": "The person opens the door.",
                "options": [
                    "(A): The person opens the door.",
                    "(B): The person closes a window.",
                    "(C): The person sits down.",
                    "(D): The person walks away.",
                ],
                "correct_answer": "A",
                "core_frames_paths": [frame.name],
            }
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(annotation) + "\n", encoding="utf-8")
            identifier = row_id(annotation)
            prediction_paths = {}
            prediction_maps = {}
            for arm, prediction in (
                ("base", "The person opens the door."),
                ("route_a", "A person opens a door."),
            ):
                path = root / f"{arm}.jsonl"
                row = {"id": identifier, "mode": "answer", "prediction": prediction}
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                prediction_paths[arm] = path
                prediction_maps[arm] = {identifier: row}
            jobs = build_jobs([annotation], prediction_maps["base"], prediction_maps["route_a"], root)
            judgments = []
            for job in jobs:
                scores = [
                    {
                        "candidate_id": candidate["candidate_id"],
                        "similarity": 90 if candidate["kind"] == "reference" else 20,
                        "reason": "synthetic fixture",
                    }
                    for candidate in job["candidates"]
                ]
                judgments.append({
                    "protocol": PROTOCOL,
                    "judge_model": "multimodal-model",
                    **job,
                    "scores": scores,
                    "api_audit": {"request_id": "fixture", "request_sha256": "0" * 64, "attempts": 1},
                    **verdict(90.0, [20.0, 20.0, 20.0], 80.0),
                })
            judgments.sort(key=lambda item: (item["row_id"], item["arm"]))
            judgments_path = root / "judgments.jsonl"
            judgments_path.write_bytes(b"".join(canonical_bytes(row) + b"\n" for row in judgments))
            metadata_path = root / "metadata.json"
            metadata_path.write_text(json.dumps({
                "protocol": PROTOCOL,
                "judge_model": "multimodal-model",
                "api_key_stored": False,
                "multimodal": True,
                "manifest_sha256": sha_file(manifest),
            }), encoding="utf-8")
            summary_path = root / "summary.json"
            summary_path.write_text(json.dumps({
                "protocol": PROTOCOL,
                "judge_model": "multimodal-model",
                "judgments_sha256": sha_file(judgments_path),
                "results": summarize(judgments),
            }), encoding="utf-8")
            output = root / "independent-validation.json"
            result = self.invoke(
                validate_main,
                "--manifest", manifest,
                "--image-root", root,
                "--base-answers", prediction_paths["base"],
                "--route-a-answers", prediction_paths["route_a"],
                "--metadata", metadata_path,
                "--judgments", judgments_path,
                "--summary", summary_path,
                "--output", output,
                "--protocol", PROTOCOL,
                "--judge-model", "multimodal-model",
                "--expected-rows", "1",
            )
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "passed")


if __name__ == "__main__":
    unittest.main()
