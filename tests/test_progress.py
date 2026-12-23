"""Resume checks use synthetic media and mock inference/providers, never real APIs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from api_transcribe import transcribe_api
from settings import DEFAULTS
from task_manager import TaskManager
from test_api_transcribe import mock_provider, write_audio
from test_reuse_pipeline import CPU, fixture_worker
from transcribe import transcribe_audio
from transcription_progress import Progress, list_records, read_record
from worker import finalize_result, run_task


def resumable_worker(kind, config, payload, directory):
    def infer(*args, progress, **kwargs):
        if progress.position == 0:
            progress.append(0, 1, "第一段")
        if config.get("_test_wait"):
            Path(config["_test_ready"]).write_text("ready")
            sleep(60)
        progress.append(1, 2, "第二段")
        return progress.text

    with patch("device_manager.resolve_device", return_value=CPU), patch("transcribe.transcribe_audio", side_effect=infer):
        return run_task(kind, config, payload, directory)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="v2t-progress-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.audio = self.root / "sample.wav"
        write_audio(self.audio, np.full(3 * 16000, 10000, dtype=np.int16))
        self.config = {**DEFAULTS, "device": "cpu", "output_dir": str(self.root / "out"),
                       "_test_calls": str(self.root / "calls"), "_test_ready": str(self.root / "ready")}
        self.source = {"kind": "path", "value": str(self.audio)}
        self.payload = {"source_type": "path", "audio": str(self.audio), "original_path": str(self.audio),
                        "title": "sample", "language": "en", "force_asr": False}

    def begin(self, **overrides):
        return Progress.begin({**self.config, **overrides}, "file:fixture", self.source, "sample", "en")

    def test_text_and_cursor_survive_reload_and_failed_checkpoint_write(self):
        p = self.begin()
        p.append(.2, 1.25, "first")
        with patch("transcription_progress._atomic_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                p.append(1.25, 2, "not committed")
        resumed = self.begin()
        self.assertEqual((resumed.position, resumed.text), (1.25, "first"))
        record = read_record(self.config["output_dir"], resumed.data["id"])
        self.assertEqual(record["segments"], [{"start": .2, "end": 1.25, "text": "first"}])
        self.assertEqual(record["source"], self.source)
        self.assertEqual(record["state"], "partial")

    def test_changed_settings_and_output_do_not_mix_partial_text(self):
        self.begin().append(0, 1, "original")
        for change in ({"model": "medium"}, {"model_root": str(self.root / "other-models")},
                       {"output_dir": str(self.root / "other-output")}, {"backend": "api", "api_model": "custom"}):
            with self.subTest(change=change):
                self.assertEqual(self.begin(**change).position, 0)
        for source_id, language in (("another-video", "en"), ("file:fixture", "zh")):
            other = Progress.begin(self.config, source_id, self.source, "sample", language)
            self.assertEqual(other.position, 0)
        self.assertEqual(self.begin().text, "original")

    def test_whisper_resume_uses_only_remaining_samples_and_original_timestamps(self):
        def interrupted():
            yield SimpleNamespace(start=.2, end=1, text="first")
            raise RuntimeError("interrupted")

        with patch("device_manager.resolve_device", return_value=CPU), \
                patch("transcribe.prepare_model", return_value=self.root), patch("faster_whisper.WhisperModel") as model:
            model.return_value.transcribe.return_value = (interrupted(), SimpleNamespace(language="en", duration=3))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                transcribe_audio(self.audio, self.root, "auto", device="cpu", progress=self.begin())
            resumed = self.begin()
            model.return_value.transcribe.return_value = (
                iter([SimpleNamespace(start=.1, end=2, text="second")]), SimpleNamespace(language="en", duration=2))
            text = transcribe_audio(self.audio, self.root, "auto", device="cpu", progress=resumed)
            self.assertEqual(len(model.return_value.transcribe.call_args.args[0]), 2 * 16000)
            self.assertEqual(model.return_value.transcribe.call_args.kwargs["language"], "en")
            self.assertTrue(model.return_value.transcribe.call_args.kwargs["vad_filter"])
        self.assertEqual(text, "first\nsecond")
        self.assertEqual(resumed.data["segments"][-1]["start"], 1.1)
        self.assertEqual(resumed.position, 3)

    def test_api_resume_never_resends_a_saved_chunk(self):
        with mock_provider(statuses=[200, 400, 200, 200]) as (url, requests):
            config = {**self.config, "backend": "api", "api_model": "fixture", "api_base_url": url, "api_chunk_seconds": 1}
            def begin():
                return Progress.begin(config, "api:fixture", self.source, "sample", "en")
            with self.assertRaises(RuntimeError):
                transcribe_api(self.audio, "en", url, "fake-key", "fixture", 1, progress=begin())
            resumed = begin()
            self.assertEqual(resumed.position, 1)
            text = transcribe_api(self.audio, "en", url, "fake-key", "fixture", 1, progress=resumed)
            self.assertEqual(text, "片段 1\n片段 3\n片段 4")
            self.assertEqual(len(requests), 4)
            self.assertEqual(resumed.position, 3)
        for file in (self.root / "out" / ".v2t-history").rglob("*.json"):
            self.assertNotIn("fake-key", file.read_text(encoding="utf-8"))

    def test_completed_local_file_skips_even_after_model_change_or_manual_edit(self):
        first = finalize_result(fixture_worker("transcribe", self.config, self.payload, self.root), self.config)
        original = Path(first["save"]["path"])
        original.write_text("manual edit\n", encoding="utf-8")
        larger = {**self.config, "model": "large-v3"}
        second = finalize_result(fixture_worker("transcribe", larger, self.payload, self.root), larger)
        self.assertEqual(second["save"]["action"], "skipped")
        self.assertEqual(second["text"], "manual edit")
        self.assertEqual(Path(self.config["_test_calls"]).read_text().splitlines(), ["small"])
        self.assertEqual(list_records(self.config["output_dir"])[0]["source"], self.source)
        original.unlink()
        third = finalize_result(fixture_worker("transcribe", larger, self.payload, self.root), larger)
        self.assertNotEqual(third["save"]["action"], "skipped")

    def test_ready_result_retries_save_without_running_model(self):
        result = resumable_worker("transcribe", self.config, self.payload, self.root)
        with patch("worker.commit_transcript", return_value={"text": result["text"], "method": result["method"],
                   "save": {"saved": False, "error": "disk full"}}):
            finalize_result(result, self.config)
        self.assertEqual(list_records(self.config["output_dir"])[0]["state"], "ready")
        with patch("transcribe.transcribe_audio", side_effect=AssertionError("Should only retry saving")):
            saved = finalize_result(run_task("transcribe", self.config, self.payload, self.root), self.config)
        self.assertTrue(saved["save"]["saved"])
        self.assertEqual(saved["text"], "第一段\n第二段")
        self.assertEqual(list_records(self.config["output_dir"])[0]["state"], "completed")
        skipped = finalize_result(run_task("transcribe", self.config, self.payload, self.root), self.config)
        self.assertEqual(skipped["save"]["action"], "skipped")
        record = list_records(self.config["output_dir"])[0]
        self.assertEqual(record["position"], 2)
        self.assertEqual(len(read_record(self.config["output_dir"], record["id"])["segments"]), 2)

    def test_completed_api_output_skips_when_local_model_is_selected(self):
        config = {**self.config, "backend": "api", "api_model": "fixture", "api_base_url": "https://provider.example/v1"}
        with patch("api_transcribe.transcribe_api", return_value="API text") as remote:
            first = finalize_result(run_task("transcribe", config, self.payload, self.root), config)
        remote.assert_called_once()
        with patch("transcribe.transcribe_audio", side_effect=AssertionError("Already complete")):
            second = finalize_result(run_task("transcribe", self.config, self.payload, self.root), self.config)
        self.assertEqual(second["save"]["action"], "skipped")
        self.assertEqual(second["save"]["path"], first["save"]["path"])

    def test_killed_worker_resumes_with_new_manager_and_preserves_original_input(self):
        manager = TaskManager(resumable_worker, finalize_result, temporary_parent=self.root / "tasks")
        self.addCleanup(manager.close)
        task = manager.start("transcribe", {**self.config, "_test_wait": True}, lambda directory: dict(self.payload))
        deadline = monotonic() + 20
        while not Path(self.config["_test_ready"]).exists():
            self.assertLess(monotonic(), deadline)
            sleep(.03)
        self.assertEqual(manager.cancel(task["task_id"])["status"], "cancelled")
        manager.close()
        self.assertTrue(self.audio.exists())
        self.assertEqual(list((self.root / "tasks").iterdir()), [])
        record = list_records(self.config["output_dir"])[0]
        self.assertEqual((record["state"], record["position"]), ("partial", 1))
        restarted = TaskManager(resumable_worker, finalize_result, temporary_parent=self.root / "tasks")
        self.addCleanup(restarted.close)
        task = restarted.start("transcribe", self.config, lambda directory: dict(self.payload))
        while task["status"] not in {"completed", "failed"}:
            self.assertLess(monotonic(), deadline)
            sleep(.03)
            task = restarted.get(task["task_id"])
        self.assertEqual(task["status"], "completed", task)
        self.assertEqual(task["result"]["resumed_from"], 1)
        self.assertEqual(task["result"]["text"], "第一段\n第二段")


if __name__ == "__main__":
    unittest.main()
