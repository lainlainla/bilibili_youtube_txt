"""Reuse recorded transcripts and safely upgrade known local Whisper results."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
from time import monotonic, sleep
import uuid

from model_manager import MODEL_CATALOG
from storage import MAX_SAVE_ATTEMPTS, _write_new_file, transcript_filename


_THREAD_LOCK = threading.RLock()
_HISTORY = ".v2t-history"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _key(source_id, language):
    # Never persist the original URL, which might contain access tokens.
    return _digest(json.dumps([source_id, language], ensure_ascii=False).encode("utf-8"))


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _regular(path, *, allow_hardlinks=False):
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode) or (not allow_hardlinks and info.st_nlink != 1):
        raise OSError("记录路径不是独立的普通文件。")
    return info


def _safe_directory(path):
    path.mkdir(exist_ok=True)
    info = path.lstat()
    if _linked(info) or not stat.S_ISDIR(info.st_mode):
        raise OSError("记录目录不能是链接或其他特殊文件。")


@contextmanager
def _locked(output_dir):
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    history = directory / _HISTORY
    with _THREAD_LOCK:
        _safe_directory(history)
        lock_path = history / "write.lock"
        if lock_path.exists() or lock_path.is_symlink():
            _regular(lock_path)
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        stream = os.fdopen(descriptor, "r+b", buffering=0)
        acquired = False
        try:
            info = os.fstat(stream.fileno())
            named = _regular(lock_path)
            if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (named.st_dev, named.st_ino):
                raise OSError("记录锁文件不安全。")
            if os.name == "nt":
                import msvcrt

                deadline = monotonic() + 15
                while True:
                    stream.seek(0)
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        acquired = True
                        break
                    except OSError:
                        if monotonic() >= deadline:
                            raise OSError("其他任务正在保存文字稿，请稍后重试。")
                        sleep(0.05)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                acquired = True
            yield directory, history
        finally:
            if acquired:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()


def _valid_name(value):
    return (isinstance(value, str) and value not in {"", ".", ".."}
            and not re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            and value == value.strip(" .") and Path(value).suffix.lower() in {".md", ".txt"})


def _requested_name(filename):
    if filename is None:
        return None
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(filename).stem).strip(" .")[:100] or "transcript"
    if stem.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        stem = "_" + stem
    return stem + (".txt" if Path(filename).suffix.lower() == ".txt" else ".md")


def _read_bytes(path, *, allow_hardlinks=False):
    before = _regular(path, allow_hardlinks=allow_hardlinks)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (not allow_hardlinks and opened.st_nlink != 1) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise OSError("文字稿在检查时发生变化。")
        data = stream.read()
        after = os.fstat(stream.fileno())
    final = _regular(path, allow_hardlinks=allow_hardlinks)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) or (
            opened.st_size, opened.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError("文字稿在检查时发生变化。")
    return data


def _load(history, key):
    path = history / f"{key}.json"
    if not path.exists() and not path.is_symlink():
        return [], False
    try:
        content = json.loads(_read_bytes(path, allow_hardlinks=True))
        if content.get("version") != 1 or content.get("key") != key or not isinstance(content.get("entries"), list):
            raise ValueError("Invalid history")
        entries = content["entries"]
        if any(not isinstance(entry, dict) or not _valid_name(entry.get("path"))
               or not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", "")))
               or entry.get("backend") not in {"local", "api", "subtitle"}
               or not isinstance(entry.get("method"), str)
               or not isinstance(entry.get("model"), (str, type(None))) for entry in entries):
            raise ValueError("Invalid entries")
        return entries, False
    except (OSError, ValueError, TypeError, AttributeError):
        return [], True


def _record(directory, entry):
    try:
        data = _read_bytes(directory / entry["path"])
        if _digest(data) != entry["sha256"]:
            return None
        return {**entry, "path": str(directory / entry["path"]), "text": data.decode("utf-8").rstrip("\r\n")}
    except (OSError, UnicodeError):
        return None


def _inspect(directory, history, key, backend, model, filename):
    entries, damaged = _load(history, key)
    requested = _requested_name(filename)
    scoped = [entry for entry in entries if requested is None or os.path.normcase(entry["path"]) == os.path.normcase(requested)]
    known = []
    for entry in scoped:
        record = _record(directory, entry)
        if record and entry["backend"] == "local" and entry["model"] in MODEL_CATALOG:
            known.append(record)
    if backend == "local" and model in MODEL_CATALOG and known:
        best = max(known, key=lambda entry: (MODEL_CATALOG[entry["model"]]["parameters_m"],
                                             Path(entry["path"]).suffix.lower() == ".md"))
        if MODEL_CATALOG[model]["parameters_m"] <= MODEL_CATALOG[best["model"]]["parameters_m"]:
            return {"action": "reuse", "message": f"已复用本地 {best['model']} 稿件，跳过重复转写。", "record": best}
        return {"action": "upgrade", "message": f"将使用 {model} 升级 {best['model']} 稿件；成功后备份并替换。", "record": best}
    if scoped or damaged:
        return {"action": "preserve", "message": "已保留原稿；来源未知、字幕、API 或已修改的稿件不会被覆盖，新稿将另存。"}
    return {"action": "new", "message": "未找到可复用的模型记录；同名旧文字稿将保留。"}


def inspect_transcript(output_dir, source_id, language, backend, model, *, title="", filename=None):
    """Check at execution time. An upgrade decision never authorizes blind replacement."""
    try:
        with _locked(output_dir) as (directory, history):
            decision = _inspect(directory, history, _key(source_id, language), backend, model, filename)
            if decision["action"] == "new":
                desired = directory / (_requested_name(filename) or (transcript_filename(title) + ".md"))
                candidates = [desired, desired.with_suffix(".txt")] if filename is None else [desired]
                if any(path.exists() or path.is_symlink() for path in candidates):
                    decision = {"action": "preserve", "message": "已有同名文字稿，但没有可验证的模型记录；新稿将另存。"}
            return decision
    except OSError as error:
        return {"action": "preserve", "message": "复用记录暂不可用，新稿将安全另存。",
                "warning": f"无法检查复用记录：{error}"}


def _write_index(history, key, entries):
    destination = history / f"{key}.json"
    _atomic_json(destination, {"version": 1, "key": key, "entries": entries})


def _atomic_json(destination, content):
    if destination.exists() or destination.is_symlink():
        # Atomic replacement changes this directory entry, not a linked snapshot's inode.
        _regular(destination, allow_hardlinks=True)
    descriptor, temporary = tempfile.mkstemp(prefix="index-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(content, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(1, MAX_SAVE_ATTEMPTS + 1):
            try:
                os.replace(temporary, destination)
                break
            except PermissionError:
                # Windows readers may briefly deny replacement. Keep the old
                # snapshot until the complete new snapshot can replace it.
                if attempt == MAX_SAVE_ATTEMPTS:
                    raise
                sleep(0.2 * attempt)
    finally:
        Path(temporary).unlink(missing_ok=True)


def completed_transcript(output_dir, source_id, language, *, filename=None):
    """All recorded sources can be skipped; manual edits remain the user's result."""
    with _locked(output_dir) as (directory, history):
        entries, _ = _load(history, _key(source_id, language))
        requested = _requested_name(filename)
        for entry in reversed(entries):
            if requested is not None and os.path.normcase(entry["path"]) != os.path.normcase(requested):
                continue
            try:
                path = directory / entry["path"]
                data = _read_bytes(path)
                text = data.decode("utf-8").rstrip("\r\n")
                if text.strip():
                    return {**entry, "path": str(path), "text": text, "sha256": _digest(data)}
            except (OSError, UnicodeError):
                continue
    return None


def _register(directory, history, key, path, text_bytes, backend, model, method):
    entries, _ = _load(history, key)
    entries = [entry for entry in entries if entry["path"] != path.name]
    entries.append({"path": path.name, "sha256": _digest(text_bytes), "backend": backend,
                    "model": None if backend == "subtitle" else model, "method": method})
    _write_index(history, key, entries)


def _reuse(record, message):
    return {"text": record["text"], "method": record["method"], "save": {
        "saved": True, "path": record["path"], "attempts": 0, "error": None,
        "action": "reused", "message": message}}


def _unchanged(directory, record):
    name = Path(record.get("path", "")).name
    if not _valid_name(name) or Path(record.get("path", "")) != directory / name:
        return False
    try:
        return _digest(_read_bytes(directory / name)) == record.get("sha256")
    except OSError:
        return False


def _write_backup(history, key, data, extension=".md"):
    backups = history / "backups"
    _safe_directory(backups)
    path = backups / f"{key[:12]}-{uuid.uuid4().hex}{extension}"
    try:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path


def _save_new(text, title, output_dir, filename, attempts_used=0):
    """Reuse exclusive file creation, sharing the three-attempt budget with upgrades."""
    error = "原稿在保存期间发生变化，保存尝试次数已用完"
    for attempt in range(attempts_used + 1, MAX_SAVE_ATTEMPTS + 1):
        try:
            directory = Path(output_dir).expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)
            stem = Path(_requested_name(filename)).stem if filename is not None else transcript_filename(title)
            extension = Path(_requested_name(filename)).suffix if filename is not None else ".md"
            path = _write_new_file(directory, stem, text, extension)
            return {"saved": True, "path": str(path), "attempts": attempt, "error": None}
        except OSError as exception:
            error = str(exception)
            if attempt < MAX_SAVE_ATTEMPTS:
                sleep(0.2 * attempt)
    return {"saved": False, "path": None, "attempts": MAX_SAVE_ATTEMPTS,
            "error": f"自动保存失败（已尝试 3 次）：{error}。文字稿仍可复制或下载。"}


def _upgrade(directory, history, key, record, data):
    """The caller owns the directory lock; recheck immediately before replace."""
    error = ""
    backup = None
    for attempt in range(1, MAX_SAVE_ATTEMPTS + 1):
        temporary = None
        try:
            if not _unchanged(directory, record):
                return {"changed": True, "attempts": attempt - 1}
            descriptor, temporary = tempfile.mkstemp(prefix="transcript-", suffix=".tmp", dir=directory)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if backup is None:
                original = _read_bytes(Path(record["path"]))
                if _digest(original) != record["sha256"]:
                    return {"changed": True, "attempts": attempt}
                backup = _write_backup(history, key, original, Path(record["path"]).suffix.lower())
            if not _unchanged(directory, record):
                return {"changed": True, "attempts": attempt}
            os.replace(temporary, record["path"])
            return {"saved": True, "path": record["path"], "attempts": attempt, "error": None,
                    "action": "upgraded", "message": "已升级替换，原稿已备份。", "backup_path": str(backup)}
        except OSError as exception:
            error = str(exception)
            if attempt < MAX_SAVE_ATTEMPTS:
                sleep(0.2 * attempt)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
    return {"saved": False, "path": None, "attempts": MAX_SAVE_ATTEMPTS,
            "error": f"升级保存失败（已尝试 3 次）：{error}。原稿已保留，新稿仍可复制或下载。",
            "action": "preserved", "message": "已保留原稿，升级保存失败。"}


def _commit_recorded(text, title, output_dir, *, source_id, language, backend, model,
                     method, decision, filename=None):
    """Commit complete text once; concurrent or edited originals are never downgraded."""
    with _locked(output_dir) as (directory, history):
        key = _key(source_id, language)
        if decision.get("action") == "skip":
            record = decision["record"]
            if not _unchanged(directory, record):
                raise RuntimeError("已完成稿在检查后发生变化；未覆盖原稿，请重新提交。")
            result = _reuse(record, "已完成，已跳过重复转录。")
            result["save"]["action"] = "skipped"
            return result
        if decision.get("action") == "reuse":
            record = decision.get("record", {})
            if not _unchanged(directory, record):
                raise RuntimeError("待复用的文字稿已被修改或删除，原稿未覆盖；请重新提交任务。")

        current = decision if decision.get("action") == "reuse" else _inspect(directory, history, key, backend, model, filename)
        if decision.get("redo") and current["action"] == "reuse":
            current = {"action": "preserve"}  # Explicit same/smaller-model reruns save a new copy.
        legacy_markdown = (filename is None and current.get("record") is not None
                           and Path(current["record"]["path"]).suffix.lower() == ".txt")
        if current["action"] == "reuse" and not legacy_markdown:
            return _reuse(current["record"], current["message"])
        if current["action"] == "reuse":
            record = current["record"]
            text, method, backend, model = record["text"], record["method"], record["backend"], record["model"]

        previous = decision.get("record")
        changed = previous is not None and not _unchanged(directory, previous)
        data = (text.rstrip("\r\n") + "\n").encode("utf-8")
        save = None
        attempts_used = 0
        if current["action"] == "upgrade" and not changed and not legacy_markdown:
            save = _upgrade(directory, history, key, current["record"], data)
            if save.get("changed"):
                changed = True
                attempts_used = save["attempts"]
                save = None
        if save is None:
            desired = directory / (_requested_name(filename) or (transcript_filename(title) + ".md"))
            collision = desired.exists() or desired.is_symlink()
            save = _save_new(text, title, directory, filename, attempts_used)
            preserve = changed or collision or current["action"] == "preserve" or decision.get("action") == "preserve"
            save.update(action="preserved" if preserve else "saved",
                        message="已保留原稿，新稿另存。" if preserve else "已保存新稿。")
            if legacy_markdown:
                save.update(action="reused" if current["action"] == "reuse" else "upgraded",
                            message="已复用旧 TXT 并另存 Markdown，原稿保留。" if current["action"] == "reuse"
                            else "已生成升级后的 Markdown，旧 TXT 保留。")
        if save["saved"]:
            try:
                _register(directory, history, key, Path(save["path"]), data, backend, model, method)
            except (OSError, ValueError, TypeError) as error:
                save["warning"] = f"文字稿已保存，但复用记录写入失败：{error}。此文件会被保留，后续任务可能另存新稿。"
        return {"text": text, "method": method, "save": save}


def commit_transcript(text, title, output_dir, *, source_id, language, backend, model,
                      method, decision, filename=None):
    """History failures disable replacement; they do not discard a generated transcript."""
    try:
        return _commit_recorded(text, title, output_dir, source_id=source_id, language=language,
                                backend=backend, model=model, method=method, decision=decision, filename=filename)
    except OSError as error:
        if decision.get("action") in {"reuse", "skip"}:
            raise RuntimeError("无法安全确认待复用的文字稿；原稿未覆盖，请重新提交任务。") from error
        save = _save_new(text, title, output_dir, filename)
        save.update(action="preserved", message="复用记录不可用，原稿已保留，新稿另存。",
                    warning=f"复用记录暂不可用：{error}。本次不会替换已有文件。")
        return {"text": text, "method": method, "save": save}
