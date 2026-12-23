"""Exercise real queue workers and save commits using local, synthetic input."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from settings import DEFAULTS
from source_identity import file_identity
from task_manager import TaskManager
from transcript_history import inspect_transcript
from worker import finalize_result, run_task


CPU = {"ok": True, "resolved_device": "cpu", "compute_type": "int8", "messages": []}


def fixture_worker(kind, config, payload, directory):
    def infer(*args, **kwargs):
        with Path(config["_test_calls"]).open("a", encoding="utf-8") as stream:
            stream.write(config["model"] + "\n")
        if config.get("_test_wait"):
            Path(config["_test_ready"]).write_text("ready", encoding="utf-8")
            sleep(60)
        if config.get("_test_fail"):
            raise RuntimeError("fixture transcription failed")
        return config["model"] + " 完整稿件"

    with patch("device_manager.resolve_device", return_value=CPU), \
            patch("transcribe.transcribe_audio", side_effect=infer):
        return run_task(kind, config, payload, directory)


class ReusePipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(prefix="v2t-reuse-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audio = self.root / "sample.wav"
        self.audio.write_bytes(b"synthetic media; the decoder is mocked")
        self.config = {**DEFAULTS, "device": "cpu", "output_dir": str(self.root / "output"),
                       "_test_calls": str(self.root / "calls.txt"),
                       "_test_ready": str(self.root / "ready.txt")}
        self.payload = {"source_type": "file", "audio": str(self.audio), "title": "sample",
                        "language": "zh", "force_asr": False}

    def run_one(self, model="small", **options):
        config = {**self.config, "model": model, **options}
        return finalize_result(fixture_worker("transcribe", config, self.payload, self.root), config)

    def wait_for(self, predicate):
        deadline = monotonic() + 20
        while monotonic() < deadline:
            value = predicate()
            if value:
                return value
            sleep(0.02)
        self.fail("Timed out waiting for fixture task")

    def test_repeated_local_content_reuses_before_loading_model(self):
        first = self.run_one()
        self.payload["title"] = "renamed file"
        second = self.run_one("tiny")
        self.assertEqual(second["save"]["action"], "skipped")
        self.assertEqual(second["text"], first["text"])
        self.assertEqual(second["save"]["path"], first["save"]["path"])
        self.assertEqual(Path(self.config["_test_calls"]).read_text(encoding="utf-8").splitlines(), ["small"])

    def test_video_reuse_does_not_fetch_media_and_upgrade_forces_actual_asr(self):
        probe = {"title": "video", "source_id": "video:test:123"}
        payload = {"source_type": "url", "url": "https://video.example/watch", "language": "zh",
                   "force_asr": False}
        with patch("transcribe.probe_video", return_value=probe), \
                patch("transcribe.fetch_video", return_value=("video", self.audio, None)) as fetch:
            first = finalize_result(fixture_worker("transcribe", self.config, payload, self.root), self.config)
            fetch.reset_mock()
            cached = finalize_result(fixture_worker("transcribe", self.config, payload, self.root), self.config)
            fetch.assert_not_called()
            self.assertEqual(cached["save"]["action"], "skipped")
            larger = {**self.config, "model": "medium"}
            skipped = finalize_result(fixture_worker("transcribe", larger, payload, self.root), larger)
            self.assertEqual(skipped["save"]["action"], "skipped")
            payload["redo"] = True
            upgraded = finalize_result(fixture_worker("transcribe", larger, payload, self.root), larger)
            self.assertTrue(fetch.call_args.args[4])
            self.assertEqual(upgraded["save"]["action"], "upgraded")
            self.assertEqual(upgraded["save"]["path"], first["save"]["path"])
            self.assertIn("medium", Path(first["save"]["path"]).read_text(encoding="utf-8"))
            self.assertIn("small", Path(upgraded["save"]["backup_path"]).read_text(encoding="utf-8"))

    def test_captions_are_not_labelled_as_selected_model(self):
        config = {**self.config, "model": "large-v3"}
        payload = {"source_type": "url", "url": "https://video.example/watch", "language": "zh",
                   "force_asr": False}
        with patch("transcribe.probe_video", return_value={"title": "video", "source_id": "video:test:caption"}), \
                patch("transcribe.fetch_video", return_value=("video", None, "网站字幕")), \
                patch("transcribe.transcribe_audio") as infer:
            result = finalize_result(run_task("transcribe", config, payload, self.root), config)
        infer.assert_not_called()
        self.assertEqual(result["method"], "站内字幕")
        from transcription_progress import list_records
        record = list_records(config["output_dir"])[0]
        self.assertEqual(record["backend"], "subtitle")
        self.assertIsNone(record["model"])
        decision = inspect_transcript(config["output_dir"], "video:test:caption", "zh", "local", "small")
        self.assertEqual(decision["action"], "preserve")

    def test_failed_larger_model_preserves_saved_text(self):
        first = self.run_one()
        self.payload["redo"] = True
        before = Path(first["save"]["path"]).read_bytes()
        with self.assertRaisesRegex(RuntimeError, "fixture transcription failed"):
            self.run_one("medium", _test_fail=True)
        self.assertEqual(Path(first["save"]["path"]).read_bytes(), before)
        decision = inspect_transcript(self.config["output_dir"], file_identity(self.audio), "zh", "local", "small")
        self.assertEqual(decision["action"], "reuse")

    def test_queue_rechecks_each_item_and_only_infers_for_upgrade(self):
        manager = TaskManager(fixture_worker, finalize_result, temporary_parent=self.root / "tasks")
        self.addCleanup(manager.close)
        identifiers = []
        for model in ("small", "small", "medium"):
            entry = manager.enqueue("transcribe", {**self.config, "model": model},
                                    lambda directory: {**self.payload, "redo": model == "medium"}, label=model)
            identifiers.append(entry["task_id"])
        manager.start_queue()

        def finished():
            state = manager.queue_state()
            return state if not state["active"] and not state["pending"] else None

        self.wait_for(finished)
        tasks = [manager.get(identifier) for identifier in identifiers]
        self.assertEqual([task["status"] for task in tasks], ["completed"] * 3, tasks)
        self.assertEqual([task["result"]["save"]["action"] for task in tasks], ["saved", "skipped", "upgraded"])
        self.assertEqual(Path(self.config["_test_calls"]).read_text(encoding="utf-8").splitlines(), ["small", "medium"])
        self.assertEqual(list((self.root / "tasks").iterdir()), [])

    def test_cancel_upgrade_never_publishes_or_changes_old_record(self):
        first = self.run_one()
        self.payload["redo"] = True
        before = Path(first["save"]["path"]).read_bytes()
        manager = TaskManager(fixture_worker, finalize_result, temporary_parent=self.root / "tasks")
        self.addCleanup(manager.close)
        task = manager.start("transcribe", {**self.config, "model": "medium", "_test_wait": True},
                             lambda directory: dict(self.payload))
        self.wait_for(lambda: Path(self.config["_test_ready"]).exists())
        stopped = manager.cancel(task["task_id"])
        self.assertEqual(stopped["status"], "cancelled")
        self.assertEqual(Path(first["save"]["path"]).read_bytes(), before)
        decision = inspect_transcript(self.config["output_dir"], file_identity(self.audio), "zh", "local", "small")
        self.assertEqual(decision["action"], "reuse")


if __name__ == "__main__":
    unittest.main()
