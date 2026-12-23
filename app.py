"""Local web UI with selectable devices and cancellable process-isolated tasks."""

import atexit
from pathlib import Path
import re
import secrets
from urllib.parse import urlsplit, urlunsplit

from flask import Flask, jsonify, render_template, request

from api_transcribe import api_preflight
from model_manager import MODEL_CATALOG, assess_model
from settings import ROOT, effective_api_key, load_settings, public_settings, save_settings, validate_settings
from storage import save_transcript
from transcription_progress import list_records, read_record, retry_record
from source_identity import file_identity
from transcript_history import _key
from task_manager import TaskBusyError, TaskManager, retry_source_key
from worker import finalize_result, refresh_cuda_environment, run_task


app = Flask(__name__)
MAX_UPLOAD = 10 * 1024 ** 3
app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD + 1024 ** 2,
                  TRUSTED_HOSTS=["127.0.0.1", "localhost"],
                  LOCAL_TOKEN=secrets.token_urlsafe(32))
refresh_cuda_environment()
tasks = TaskManager(run_task, finalize_result, temporary_parent=ROOT / ".cache" / "tasks")
atexit.register(tasks.close)


def normalize_video_url(value):
    """Accept pasted domains without changing short-link or subdomain hosts."""
    url = value.strip()
    invalid = "请输入有效的视频链接，例如 bilibili.com/video/BV… 。"
    if not url or any(character.isspace() for character in url):
        raise ValueError(invalid)
    if url.startswith("//"):
        url = "https:" + url
    elif "://" not in url:
        # A domain with a numeric port is not a URI scheme.
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", url) and not re.match(r"^[^/:]+:\d+(?:[/#?]|$)", url):
            raise ValueError(invalid)
        url = "https://" + url
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(invalid)
        parsed.port  # Reject invalid and out-of-range ports before starting work.
    except ValueError:
        raise ValueError(invalid) from None
    if parsed.hostname in {"bilibili.com", "youtube.com"}:
        # www is a hostname component, not a universal URL prefix.
        userinfo, separator, host = parsed.netloc.rpartition("@")
        parsed = parsed._replace(netloc=(userinfo + separator if separator else "") + "www." + host)
    return urlunsplit(parsed)


@app.before_request
def protect_local_writes():
    if request.path.startswith("/api/") and request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            return jsonify(error="请从本机页面发起操作。"), 403
        token = request.headers.get("X-V2T-Token", "")
        if not secrets.compare_digest(token, app.config["LOCAL_TOKEN"]):
            return jsonify(error="页面连接已过期，请刷新后再试。"), 403


@app.get("/")
def index():
    return render_template("index.html", local_token=app.config["LOCAL_TOKEN"])


@app.get("/api/settings")
def get_settings():
    models = [{"id": name, "label": item.get("label", name)} for name, item in MODEL_CATALOG.items()]
    return jsonify(settings=public_settings(load_settings()), models=models)


@app.post("/api/settings")
def update_settings():
    return jsonify(settings=public_settings(save_settings(request.get_json())))


def request_config():
    return validate_settings(request.get_json(), load_settings())


@app.post("/api/assess")
def assess():
    config = request_config()
    if config["backend"] == "api":
        report = api_preflight(config["api_base_url"], effective_api_key(config), config["api_model"])
    else:
        report = assess_model(config["model"], Path(config["model_root"]), device=config["device"])
    return jsonify(report)


@app.post("/api/models/prepare")
def prepare():
    config = request_config()
    if config["backend"] != "local":
        return jsonify(error="API 模式不需要下载本地 Whisper 权重。"), 400
    return jsonify(tasks.start("prepare", config)), 202


@app.post("/api/runtime/install")
def install_gpu():
    config = request_config()
    if config["backend"] != "local":
        return jsonify(error="API 模式不需要安装 GPU 运行库。"), 400
    return jsonify(tasks.start("runtime_install", config)), 202


@app.get("/api/tasks/current")
def current_task():
    return jsonify(task=tasks.current())


@app.get("/api/tasks/<task_id>")
def task_status(task_id):
    try:
        return jsonify(tasks.get(task_id))
    except KeyError:
        return jsonify(error="任务不存在或服务已重启，请刷新页面。"), 404


@app.post("/api/tasks/<task_id>/cancel")
def cancel_task(task_id):
    try:
        return jsonify(tasks.cancel(task_id))
    except KeyError:
        return jsonify(error="任务不存在或服务已重启，请刷新页面。"), 404


@app.post("/api/tasks/<task_id>/requeue")
def requeue_task(task_id):
    try:
        saved = tasks.retry_spec(task_id)
    except KeyError:
        return jsonify(error="最近任务记录已清空，请从转录记录或输入框重新添加。"), 404
    config, setup, label = transcription_request(saved)
    return jsonify(tasks.enqueue("transcribe", config, setup, label=label, retry_key="task:" + task_id)), 202


@app.get("/api/queue")
def queue_status():
    return jsonify(tasks.queue_state())


@app.post("/api/queue/start")
def start_queue():
    return jsonify(tasks.start_queue())


@app.get("/api/records")
def transcription_records():
    return jsonify(records=list_records(load_settings()["output_dir"]))


@app.get("/api/records/<identifier>")
def transcription_record(identifier):
    return jsonify(read_record(load_settings()["output_dir"], identifier))


@app.post("/api/records/<identifier>/requeue")
def requeue_record(identifier):
    current = load_settings()
    saved = retry_record(current["output_dir"], identifier, current)
    config, setup, label = transcription_request(saved)
    return jsonify(tasks.enqueue("transcribe", config, setup, label=label, retry_key="record:" + identifier)), 202


@app.post("/api/queue/retry-unfinished")
def retry_unfinished():
    current = load_settings()
    records = list_records(current["output_dir"], limit=None)
    completed, incomplete = set(), set()
    for record in records:
        source = record["source"]
        payload = {"source_type": source["kind"], "url": source["value"],
                   "original_path": source["value"], "language": record["language"]}
        key = retry_source_key(current, payload)
        if key is not None:
            if record["state"] in {"partial", "ready"}:
                incomplete.add(key)
            elif record["state"] == "completed" and not record["output_missing"]:
                completed.add(key)

    candidates = [("task", task["task_id"], task["label"]) for task in tasks.queue_state()["recent"] if task["retry"]]
    candidates += [("record", record["id"], record["title"]) for record in records
                   if record["state"] in {"partial", "ready"}]
    summary = {"added": 0, "already_queued": 0, "skipped": []}
    seen = set()
    for kind, identifier, title in candidates:
        try:
            saved = (tasks.retry_spec(identifier) if kind == "task" else
                     retry_record(current["output_dir"], identifier, current, incomplete_only=True))
            if Path(saved["config"]["output_dir"]).resolve() != Path(current["output_dir"]).resolve():
                continue
            key = retry_source_key(saved["config"], saved["payload"])
            if key is not None:
                if key in completed and key not in incomplete:
                    continue
                if key in seen:
                    continue
                seen.add(key)
            if saved["payload"]["source_type"] == "file":
                raise ValueError("普通上传需在该项中重新选择原文件。")
            config, setup, label = transcription_request(saved)
            task = tasks.enqueue("transcribe", config, setup, label=label,
                                 retry_key=kind + ":" + identifier, deduplicate_source=True)
            summary["already_queued" if task.get("already_queued") else "added"] += 1
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            summary["skipped"].append({"title": title, "reason": str(error)})
    if summary["added"] or summary["already_queued"]:
        tasks.start_queue()
    return jsonify(retry_summary=summary), 202


@app.post("/api/queue/stop")
def stop_queue():
    return jsonify(tasks.stop_queue())


@app.post("/api/queue/<task_id>/move")
def move_queued(task_id):
    data = request.get_json()
    if not isinstance(data, dict) or data.get("direction") not in ("up", "down"):
        raise ValueError("请选择上移或下移。")
    try:
        return jsonify(tasks.move_queued(task_id, data["direction"]))
    except KeyError:
        return jsonify(error="队列项不存在，可能已被移除或服务已重启。"), 404


@app.post("/api/queue/<task_id>/remove")
def remove_queued(task_id):
    try:
        return jsonify(tasks.remove_queued(task_id))
    except KeyError:
        return jsonify(error="队列项不存在，可能已被移除或服务已重启。"), 404


def transcription_request(saved=None):
    """Capture configuration and copy request-owned uploads before returning."""
    config = load_settings()
    current_key = effective_api_key(config)
    if saved is not None:
        restored = saved["config"]
        if restored["backend"] == "api" and restored["api_base_url"].rstrip("/") != config["api_base_url"].rstrip("/"):
            raise ValueError("请先配置原任务的 API 服务地址及对应密钥，再重新入队。")
        config = dict(restored)
    config["api_key"] = current_key
    form = saved["payload"] if saved is not None else request.form
    language = form.get("language", config["language"])
    source_type = form.get("source_type", "url")
    if language not in ("auto", "zh", "en"):
        raise ValueError("请选择自动识别、中文或英文。")
    if source_type not in ("url", "file", "path"):
        raise ValueError("请选择视频链接或本地文件。")
    url = form.get("url", "").strip()
    if source_type == "url":
        url = normalize_video_url(url)
    media = request.files.get("media")
    if source_type == "file" and (not media or not media.filename):
        raise ValueError("请选择一个音频或视频文件。")
    local_path = None
    if source_type == "path":
        value = (form.get("original_path", "") if saved is not None else form.get("local_path", "")).strip().strip('"')
        local_path = Path(value).expanduser()
        if not value or not local_path.is_absolute() or not local_path.is_file():
            raise ValueError("请输入本机音视频文件的完整路径，并确认文件仍然存在。")
        local_path = local_path.resolve()
        if not 0 < local_path.stat().st_size <= MAX_UPLOAD:
            raise ValueError("请选择非空且不超过 10 GiB 的音视频文件。")
    force_asr = form.get("force_asr") in (True, "true")
    redo = form.get("redo") in (True, "true")
    uploaded_cookies = request.files.get("cookies")
    if saved is not None and saved.get("cookies_required") and (not uploaded_cookies or not uploaded_cookies.filename):
        raise ValueError("原任务使用了 Cookie 文件，请重新选择 Cookie 文件后重试。")

    def setup(directory):
        payload = {"language": language, "source_type": source_type, "url": url,
                   "force_asr": force_asr, "redo": redo, "cookies": None}
        if uploaded_cookies and uploaded_cookies.filename:
            uploaded_cookies.stream.seek(0)
            data = uploaded_cookies.stream.read(1024 ** 2 + 1)
            if len(data) > 1024 ** 2:
                raise ValueError("Cookie 文件不能超过 1 MiB。")
            cookies = directory / "cookies.txt"
            cookies.write_bytes(data)
            payload["cookies"] = str(cookies)
        if source_type == "file":
            audio = directory / ("media" + Path(media.filename).suffix)
            media.save(audio)
            if not 0 < audio.stat().st_size <= MAX_UPLOAD:
                raise ValueError("请选择非空且不超过 10 GiB 的音视频文件。")
            payload.update(title=Path(media.filename).stem, audio=str(audio), original_name=Path(media.filename).name)
        elif source_type == "path":
            payload.update(title=local_path.stem, audio=str(local_path), original_path=str(local_path))
        if saved is not None and saved.get("expected_key"):
            if _key(file_identity(payload["audio"]), language) != saved["expected_key"]:
                raise ValueError("所选文件内容与原记录不同，未加入队列；请选择原文件，或作为新任务添加。")
        return payload

    label = url if source_type == "url" else str(local_path) if source_type == "path" else Path(media.filename).name
    return config, setup, label


@app.post("/api/transcribe")
def transcribe():
    config, setup, _ = transcription_request()
    return jsonify(tasks.start("transcribe", config, setup)), 202


@app.post("/api/queue")
def enqueue_transcription():
    config, setup, label = transcription_request()
    return jsonify(tasks.enqueue("transcribe", config, setup, label=label)), 202


@app.post("/api/save")
def save_edited():
    data = request.get_json()
    if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not data["text"].strip():
        return jsonify(error="没有可保存的文字。"), 400
    if not isinstance(data.get("title", "文字稿"), str) or len(data["text"].encode("utf-8")) > 10 * 1024 ** 2:
        return jsonify(error="文字稿过大或标题无效。"), 400
    result = save_transcript(data["text"], data.get("title", "文字稿"), load_settings()["output_dir"])
    return jsonify(save=result), 200 if result["saved"] else 422


@app.errorhandler(TaskBusyError)
def task_busy(error):
    return jsonify(error=str(error)), 409


@app.errorhandler(ValueError)
def invalid_value(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(OSError)
def filesystem_error(error):
    return jsonify(error=f"本地文件操作失败：{error}"), 422


@app.errorhandler(RuntimeError)
def task_start_error(error):
    return jsonify(error=str(error)), 422


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="文件过大，请选择不超过 10 GiB 的音视频文件。"), 413


if __name__ == "__main__":
    print("打开 http://127.0.0.1:7860 使用视频转文字。", flush=True)
    app.run(host="127.0.0.1", port=7860, debug=False)
