"""Durable text/time checkpoints, separate from published transcripts."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from transcript_history import _atomic_json, _key, _load, _locked, _read_bytes, _safe_directory


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    data = json.loads(_read_bytes(path, allow_hardlinks=True))
    checksum = data.pop("checksum")
    if data.get("version") != 1 or _hash(data) != checksum:
        raise ValueError("Invalid checkpoint")
    return data


def _write(path, data):
    _atomic_json(path, {**data, "checksum": _hash(data)})


def _folder(history):
    directory = history / "progress"
    _safe_directory(directory)
    return directory


def _path(directory, identifier):
    if not re.fullmatch(r"[0-9a-f]{64}", identifier):
        raise ValueError("无效的转录记录。")
    return directory / (identifier + ".json")


def time_label(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class Progress:
    def __init__(self, output_dir, data, report=None):
        self.output_dir = output_dir
        self.data = data
        self.report = report

    @classmethod
    def begin(cls, config, source_id, source, title, language, *, force_asr=False, redo=False):
        backend = config["backend"]
        settings = {"backend": backend, "model": config["model"] if backend == "local" else config["api_model"],
                    "language": language, "force_asr": force_asr, "filename": config.get("_output_filename")}
        if backend == "local":
            settings["model_directory"] = str(Path(config.get("_model_dir") or
                                                   Path(config["model_root"]) / config["model"]).expanduser().resolve())
        else:
            # The endpoint distinguishes providers; credentials are never stored.
            settings["endpoint_hash"] = _hash(config["api_base_url"].rstrip("/"))
            settings["chunk_seconds"] = config["api_chunk_seconds"]
        key = _key(source_id, language)
        identifier = _hash([key, settings])
        with _locked(config["output_dir"]) as (_, history):
            path = _path(_folder(history), identifier)
            data = None
            if path.exists():
                try:
                    data = _read(path)
                except (OSError, ValueError, KeyError) as error:
                    raise RuntimeError("断点记录无法读取，原记录未覆盖；请备份后移走该记录或更换保存目录。") from error
            if data is None or data["state"] == "completed":
                data = {"version": 1, "id": identifier, "key": key, "settings": settings,
                        "state": "partial", "segments": [], "position": 0.0, "detected_language": None,
                        "revision": data["revision"] + 1 if data else 0}
            else:
                data["revision"] += 1
            data.update(source=source, title=title, redo=redo, updated_at=_now())
            _write(path, data)
        progress = cls(config["output_dir"], data, config.get("_progress_report"))
        if progress.report:
            stage = f"从 {time_label(progress.position)} 断点继续" if progress.position else "正在处理，完成片段后自动保存"
            if data["state"] == "ready":
                stage = "文字已生成，正在重试保存完整结果"
            progress.report(stage)
        return progress

    @property
    def position(self):
        return self.data["position"]

    @property
    def text(self):
        if self.data["state"] in {"ready", "completed"}:
            return self.data["text"]
        return "\n".join(segment["text"] for segment in self.data["segments"] if segment["text"])

    def _save(self, **changes):
        with _locked(self.output_dir) as (_, history):
            path = _path(_folder(history), self.data["id"])
            current = _read(path)
            if current["revision"] != self.data["revision"]:
                raise RuntimeError("另一任务已更新此断点，已停止本次写入；请重新提交。")
            data = {**self.data, **changes, "revision": current["revision"] + 1, "updated_at": _now()}
            _write(path, data)
            self.data = data
        if self.report:
            self.report(f"已保存至 {time_label(self.position)}；停止后可从此处继续")

    def language(self, language):
        if language not in {"zh", "en"}:
            raise ValueError("仅支持中英文转录。")
        if self.data.get("detected_language") != language:
            self._save(detected_language=language)

    def append(self, start, end, text):
        start, end = float(start), float(end)
        if not all(map(math.isfinite, (start, end))) or start < 0 or end < start or end < self.position:
            raise ValueError("转录片段时间无效，未推进断点。")
        segment = {"start": start, "end": end, "text": text.strip()}
        # Text and its cursor are one atomic snapshot: never advance without text.
        self._save(segments=[*self.data["segments"], segment], position=end)

    def ready(self, text, *, method, backend, model):
        self._save(state="ready", text=text, method=method, backend=backend, model=model)

    def reference(self):
        return {"id": self.data["id"], "revision": self.data["revision"]}


def mark_completed(output_dir, reference, result):
    if not result["save"]["saved"]:
        return
    with _locked(output_dir) as (_, history):
        path = _path(_folder(history), reference["id"])
        data = _read(path)
        if data["revision"] != reference["revision"]:
            return  # Do not clear a newer task's progress.
        data.update(state="completed", text=result["text"], output=result["save"]["path"],
                    method=result["method"], updated_at=_now(), revision=data["revision"] + 1)
        entries, _ = _load(history, data["key"])
        for entry in entries:
            if entry["path"] == Path(data["output"]).name:
                data.update(backend=entry["backend"], model=entry["model"])
        _write(path, data)


def remember_completed(output_dir, source_id, source, title, language, record):
    """Give old complete records a source label without guessing their provenance."""
    key = _key(source_id, language)
    identifier = _hash([key, "completed", record["path"]])
    data = {"version": 1, "id": identifier, "key": key, "source": source, "title": title,
            "settings": {"language": language}, "state": "completed", "segments": [], "position": 0,
            "text": record["text"], "output": record["path"], "method": record["method"],
            "backend": record["backend"], "model": record["model"], "updated_at": _now(), "revision": 0}
    with _locked(output_dir) as (_, history):
        folder = _folder(history)
        for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                previous = _read(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (previous["key"] == key and previous["state"] == "completed"
                    and previous.get("output") == record["path"]
                    and previous.get("backend") == record["backend"] and previous.get("model") == record["model"]):
                # Repeated skips keep the original segment ranges rather than creating duplicates.
                previous.update(source=source, title=title, updated_at=_now(), revision=previous["revision"] + 1)
                _write(path, previous)
                return
        _write(_path(folder, identifier), data)


def read_record(output_dir, identifier):
    with _locked(output_dir) as (_, history):
        path = _path(_folder(history), identifier)
        try:
            data = _read(path)
        except (OSError, ValueError, KeyError) as error:
            raise ValueError("记录不存在或已损坏。") from error
        text = Progress(output_dir, data).text
        if data["state"] == "completed":
            output = Path(data["output"])
            if output.parent != Path(output_dir).expanduser().resolve():
                raise ValueError("文字稿路径不属于当前保存目录。")
            try:
                text = _read_bytes(output, allow_hardlinks=True).decode("utf-8")
            except (OSError, UnicodeError):
                raise ValueError("完成稿已移走或删除，请重新转录。") from None
        return {**_summary(data), "text": text, "segments": data["segments"]}


def retry_record(output_dir, identifier, current_config, *, incomplete_only=False):
    """Reconstruct a request without storing or replaying credentials."""
    with _locked(output_dir) as (_, history):
        try:
            data = _read(_path(_folder(history), identifier))
        except (OSError, ValueError, KeyError) as error:
            raise ValueError("记录不存在或已损坏。") from error
    if data["state"] not in {"partial", "ready", "completed"}:
        raise ValueError("该记录暂不能重新入队。")
    completed = data["state"] == "completed"
    if completed and incomplete_only:
        raise ValueError("该记录已经完成，已跳过。")
    selected, source = data["settings"], data["source"]
    config = dict(current_config)
    config.update(language=selected["language"], _output_filename=selected.get("filename"))
    # Imported complete records only have a language, not the original run settings.
    # In that case use the user's current settings rather than guessing a model path/provider.
    if "backend" in selected:
        config["backend"] = selected["backend"]
    elif not completed:
        raise ValueError("未完成记录缺少原始设置，请重新添加来源。")
    if selected.get("backend") == "local":
        config.update(model=selected["model"], _model_dir=selected["model_directory"],
                      model_root=str(Path(selected["model_directory"]).parent))
    elif selected.get("backend") == "api":
        if _hash(config["api_base_url"].rstrip("/")) != selected["endpoint_hash"]:
            raise ValueError("请先在设置中恢复原任务的 API 服务地址和对应密钥，再重新入队。")
        config.update(api_model=selected["model"], api_chunk_seconds=selected["chunk_seconds"])
    payload = {"source_type": "file" if source["kind"] == "upload" else source["kind"],
               "language": selected["language"], "force_asr": completed or selected.get("force_asr", False),
               "redo": completed or data.get("redo", False)}
    if source["kind"] == "url":
        payload["url"] = source["value"]
    elif source["kind"] == "path":
        payload["original_path"] = source["value"]
    return {"config": config, "payload": payload,
            "expected_key": data["key"] if source["kind"] != "url" else None}


def _summary(data):
    return {key: data.get(key) for key in ("id", "source", "title", "state", "position", "updated_at", "output")} | {
        "model": data["model"] if "model" in data else data["settings"].get("model"),
        "language": data["settings"]["language"], "backend": data.get("backend") or data["settings"].get("backend"),
        "redo": data.get("redo", False), "force_asr": data["settings"].get("force_asr", False),
        "output_missing": data["state"] == "completed" and not Path(data["output"]).is_file()}


def list_records(output_dir, *, limit=50):
    directory = Path(output_dir).expanduser().resolve() / ".v2t-history" / "progress"
    if not directory.exists():
        return []
    records, completed = [], set()
    with _locked(output_dir) as (_, history):
        for path in sorted(_folder(history).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = _read(path)
                if data["state"] == "completed":
                    if data["output"] in completed:
                        continue
                    completed.add(data["output"])
                records.append(_summary(data))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if limit is not None and len(records) >= limit:
                break
    return records
