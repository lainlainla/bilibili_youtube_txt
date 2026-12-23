import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import transcript_history as history


def concurrent_commit(folder, model):
    history.commit_transcript(model, "video", folder, source_id="video:1", language="zh",
                              backend="local", model=model, method=model,
                              decision={"action": "new"})


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def inspect(self, model="small", *, backend="local", source="video:1", language="zh", filename=None):
        return history.inspect_transcript(self.folder, source, language, backend, model, filename=filename)

    def commit(self, text="original", model="small", *, backend="local", source="video:1",
               language="zh", filename=None, decision=None):
        if decision is None:
            decision = self.inspect(model, backend=backend, source=source, language=language, filename=filename)
        return history.commit_transcript(text, "video", self.folder, source_id=source,
                                         language=language, backend=backend, model=model,
                                         method=f"{backend}:{model}", decision=decision, filename=filename)

    def test_reuse_same_and_smaller_model_and_upgrade_with_backup(self):
        original = self.commit()
        path = Path(original["save"]["path"])
        self.assertEqual(path.suffix, ".md")
        for model in ("small", "base", "tiny"):
            decision = self.inspect(model)
            self.assertEqual(decision["action"], "reuse")
            reused = self.commit("discarded", model, decision=decision)
            self.assertEqual(reused["text"], "original")
            self.assertEqual(reused["method"], "local:small")
            self.assertEqual(reused["save"]["attempts"], 0)
        self.assertEqual(self.inspect("medium")["action"], "upgrade")
        result = self.commit("upgraded", "medium")
        self.assertEqual(result["save"]["action"], "upgraded")
        self.assertEqual(result["save"]["path"], str(path))
        self.assertEqual(path.read_text(encoding="utf-8"), "upgraded\n")
        self.assertEqual(Path(result["save"]["backup_path"]).read_text(encoding="utf-8"), "original\n")
        self.assertEqual(self.inspect("turbo")["action"], "upgrade")
        self.commit("turbo", "turbo")
        self.assertEqual(self.inspect("medium")["action"], "reuse")
        self.assertEqual(self.inspect("large-v3")["action"], "upgrade")

    def test_identity_language_and_explicit_filename_are_separate(self):
        self.commit(filename="chosen.txt", source="bilibili:1:p1")
        self.assertEqual(self.inspect(source="bilibili:1:p2")["action"], "new")
        self.assertEqual(self.inspect(source="bilibili:1:p1", language="en")["action"], "new")
        self.assertEqual(self.inspect(source="bilibili:1:p1", filename="other.txt")["action"], "new")
        self.assertEqual(self.inspect(source="bilibili:1:p1", filename="chosen.txt")["action"], "reuse")
        with tempfile.TemporaryDirectory() as other:
            self.assertEqual(history.inspect_transcript(other, "bilibili:1:p1", "zh", "local", "small")["action"], "new")

    def test_recorded_txt_reuse_exports_markdown_without_retranscribing(self):
        legacy = self.commit(filename="transcript_video.txt")
        original = Path(legacy["save"]["path"])
        result = self.commit("discarded", "tiny")
        markdown = Path(result["save"]["path"])
        self.assertEqual(result["save"]["action"], "reused")
        self.assertEqual(markdown.suffix, ".md")
        self.assertEqual(markdown.read_text(encoding="utf-8"), "original\n")
        self.assertEqual(original.read_text(encoding="utf-8"), "original\n")
        self.assertEqual(self.inspect()["record"]["model"], "small")
        self.assertEqual(self.commit()["save"]["path"], str(markdown))

    def test_recorded_txt_upgrade_creates_markdown_and_retains_original(self):
        legacy = self.commit(filename="transcript_video.txt")
        original = Path(legacy["save"]["path"])
        result = self.commit("medium result", "medium")
        self.assertEqual(result["save"]["action"], "upgraded")
        self.assertEqual(Path(result["save"]["path"]).suffix, ".md")
        self.assertEqual(Path(result["save"]["path"]).read_text(encoding="utf-8"), "medium result\n")
        self.assertEqual(original.read_text(encoding="utf-8"), "original\n")
        self.assertEqual(self.inspect()["record"]["model"], "medium")

    def test_subtitle_api_and_unknown_models_are_protected(self):
        for backend, model in (("subtitle", None), ("api", "whisper-1"), ("local", "custom")):
            with self.subTest(backend=backend):
                source = f"video:{backend}:{model}"
                original = self.commit(backend=backend, model=model, source=source)
                path = Path(original["save"]["path"])
                decision = self.inspect("large-v3", source=source)
                self.assertEqual(decision["action"], "preserve")
                result = self.commit("new", "large-v3", source=source, decision=decision)
                self.assertEqual(result["save"]["action"], "preserved")
                self.assertNotEqual(result["save"]["path"], str(path))
                self.assertEqual(path.read_text(encoding="utf-8"), "original\n")

    def test_edited_original_before_execution_and_during_upgrade(self):
        first = self.commit()
        path = Path(first["save"]["path"])
        decision = self.inspect("medium")
        path.write_text("manual edits", encoding="utf-8")
        self.assertEqual(self.inspect("small")["action"], "preserve")
        result = self.commit("new medium", "medium", decision=decision)
        self.assertEqual(result["save"]["action"], "preserved")
        self.assertEqual(path.read_text(encoding="utf-8"), "manual edits")
        self.assertNotEqual(result["save"]["path"], str(path))

    def test_reuse_rechecks_file_and_rejects_changed_cached_text(self):
        result = self.commit()
        decision = self.inspect()
        Path(result["save"]["path"]).write_text("manual", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "重新提交"):
            self.commit("cached", decision=decision)
        self.assertEqual(len(list(self.folder.glob("*.md"))), 1)

    def test_commit_rechecks_concurrent_stronger_result(self):
        stale = self.inspect("small")
        stronger = self.commit("medium result", "medium")
        result = self.commit("small result", "small", decision=stale)
        self.assertEqual(result["save"]["action"], "reused")
        self.assertEqual(result["save"]["path"], stronger["save"]["path"])
        self.assertEqual(result["text"], "medium result")
        self.assertEqual(result["method"], "local:medium")

    @patch("transcript_history.sleep")
    def test_backup_or_replace_failure_never_loses_original(self, sleep):
        first = self.commit()
        path = Path(first["save"]["path"])
        for target in ("transcript_history._write_backup", "transcript_history.os.replace"):
            with self.subTest(target=target), patch(target, side_effect=OSError("denied")) as operation:
                result = self.commit("new", "medium")
                self.assertFalse(result["save"]["saved"])
                self.assertEqual(result["save"]["attempts"], 3)
                self.assertEqual(operation.call_count, 3)
                self.assertEqual(path.read_text(encoding="utf-8"), "original\n")
                self.assertEqual(self.inspect()["action"], "reuse")
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    @patch("transcript_history.sleep")
    def test_checkpoint_replace_retries_only_three_times_and_preserves_old_snapshot(self, sleep):
        destination = self.folder / "checkpoint.json"
        history._atomic_json(destination, {"position": 1})
        replace = os.replace
        calls = []

        def transient_lock(source, target):
            calls.append(target)
            if len(calls) < 3:
                raise PermissionError("temporarily open by another reader")
            replace(source, target)

        with patch("transcript_history.os.replace", side_effect=transient_lock):
            history._atomic_json(destination, {"position": 2})
        self.assertEqual(len(calls), 3)
        self.assertEqual(json.loads(destination.read_text()), {"position": 2})
        with patch("transcript_history.os.replace", side_effect=PermissionError("still locked")) as operation:
            with self.assertRaises(PermissionError):
                history._atomic_json(destination, {"position": 3})
            self.assertEqual(operation.call_count, 3)
        self.assertEqual(json.loads(destination.read_text()), {"position": 2})
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    def test_legacy_and_damaged_metadata_only_allow_new_files(self):
        legacy = self.folder / "transcript_video.txt"
        legacy.write_text("legacy", encoding="utf-8")
        first = self.commit()
        self.assertEqual(first["save"]["action"], "preserved")
        self.assertNotEqual(first["save"]["path"], str(legacy))
        index = next((self.folder / ".v2t-history").glob("*.json"))
        index.write_text("broken", encoding="utf-8")
        self.assertEqual(self.inspect("medium")["action"], "preserve")
        second = self.commit("new", "medium")
        self.assertNotEqual(second["save"]["path"], first["save"]["path"])
        self.assertEqual(legacy.read_text(encoding="utf-8"), "legacy")
        self.assertEqual(Path(first["save"]["path"]).read_text(encoding="utf-8"), "original\n")

    def test_metadata_failure_reports_saved_and_never_guesses_existing_model(self):
        with patch("transcript_history._write_index", side_effect=OSError("metadata blocked")):
            result = self.commit()
        self.assertTrue(result["save"]["saved"])
        self.assertIn("warning", result["save"])
        again = self.commit("second", "tiny")
        self.assertNotEqual(result["save"]["path"], again["save"]["path"])
        self.assertEqual(Path(result["save"]["path"]).read_text(encoding="utf-8"), "original\n")

    def test_unavailable_history_falls_back_without_losing_generated_text(self):
        (self.folder / ".v2t-history").write_text("not a directory", encoding="utf-8")
        decision = self.inspect()
        self.assertEqual(decision["action"], "preserve")
        self.assertIn("warning", decision)
        first = self.commit("new", decision=decision)
        self.assertTrue(first["save"]["saved"])
        self.assertEqual(first["text"], "new")
        self.assertIn("warning", first["save"])
        second = self.commit("another", decision=decision)
        self.assertNotEqual(first["save"]["path"], second["save"]["path"])
        self.assertEqual(Path(first["save"]["path"]).read_text(encoding="utf-8"), "new\n")

    def test_final_hash_check_preserves_edit_made_while_preparing_backup(self):
        first = self.commit()
        path = Path(first["save"]["path"])
        real_backup = history._write_backup
        def edit_after_backup(*args):
            backup = real_backup(*args)
            path.write_text("last moment edit", encoding="utf-8")
            return backup
        with patch("transcript_history._write_backup", side_effect=edit_after_backup):
            result = self.commit("medium result", "medium")
        self.assertTrue(result["save"]["saved"])
        self.assertEqual(result["save"]["action"], "preserved")
        self.assertNotEqual(result["save"]["path"], str(path))
        self.assertEqual(path.read_text(encoding="utf-8"), "last moment edit")

    @patch("transcript_history.sleep")
    def test_upgrade_and_fallback_share_three_total_save_attempts(self, sleep):
        first = self.commit()
        path = Path(first["save"]["path"])
        def failed_backup(*args):
            path.write_text("manual edit", encoding="utf-8")
            raise OSError("backup interrupted")
        with patch("transcript_history._write_backup", side_effect=failed_backup) as backup, \
                patch("transcript_history._write_new_file", side_effect=OSError("disk full")) as create:
            result = self.commit("medium result", "medium")
        self.assertFalse(result["save"]["saved"])
        self.assertEqual(result["save"]["attempts"], 3)
        self.assertEqual(backup.call_count + create.call_count, 3)
        self.assertEqual(path.read_text(encoding="utf-8"), "manual edit")

    def test_api_model_is_recorded_but_is_never_parameter_compared(self):
        self.commit(backend="api", model="provider-model")
        index = next((self.folder / ".v2t-history").glob("*.json"))
        metadata = json.loads(index.read_text(encoding="utf-8"))
        self.assertEqual(metadata["entries"][0]["model"], "provider-model")
        self.assertEqual(self.inspect("large-v3")["action"], "preserve")

    def test_malicious_relative_entry_and_hardlink_are_not_overwritten(self):
        first = self.commit()
        index = next((self.folder / ".v2t-history").glob("*.json"))
        metadata = json.loads(index.read_text(encoding="utf-8"))
        metadata["entries"][0]["path"] = "../outside.txt"
        index.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(self.inspect("medium")["action"], "preserve")
        metadata["entries"][0]["path"] = Path(first["save"]["path"]).name
        index.write_text(json.dumps(metadata), encoding="utf-8")
        linked = self.folder / "linked.txt"
        os.link(first["save"]["path"], linked)
        self.assertEqual(self.inspect("medium")["action"], "preserve")
        self.commit("new", "medium")
        self.assertEqual(linked.read_text(encoding="utf-8"), "original\n")

    def test_hardlinked_metadata_can_upgrade_without_changing_snapshot(self):
        self.commit()
        index = next((self.folder / ".v2t-history").glob("*.json"))
        snapshot = self.folder / "metadata-snapshot.json"
        os.link(index, snapshot)
        original = snapshot.read_bytes()
        self.assertEqual(self.inspect()["action"], "reuse")
        result = self.commit("medium result", "medium")
        self.assertEqual(result["save"]["action"], "upgraded")
        self.assertEqual(snapshot.read_bytes(), original)
        self.assertNotEqual(index.read_bytes(), original)
        self.assertEqual(self.inspect()["record"]["model"], "medium")

    def test_processes_do_not_downgrade_each_other(self):
        context = multiprocessing.get_context("spawn")
        processes = [context.Process(target=concurrent_commit, args=(str(self.folder), model))
                     for model in ("tiny", "medium", "small")]
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail("Concurrent save timed out")
            self.assertEqual(process.exitcode, 0)
        decision = self.inspect("tiny")
        self.assertEqual(decision["record"]["model"], "medium")
        self.assertEqual(decision["record"]["text"], "medium")
        self.assertEqual(len(list(self.folder.glob("*.md"))), 1)


if __name__ == "__main__":
    unittest.main()
