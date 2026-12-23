"""Task computation in a disposable process; final output is committed by its parent."""

import os
from pathlib import Path

from gpu_runtime import install_runtime, publish_runtime
from model_manager import model_path, verify_model
from settings import effective_api_key
from storage import save_transcript
from source_identity import file_identity
from transcript_history import commit_transcript, completed_transcript, inspect_transcript
from transcription_progress import Progress, mark_completed, remember_completed


def refresh_cuda_environment():
    from device_manager import cuda_environment

    environment = cuda_environment()
    for key in ("PATH", "LD_LIBRARY_PATH"):
        if key in environment:
            os.environ[key] = environment[key]


def run_task(kind, config, payload, directory):
    if kind == "runtime_install":
        return {**install_runtime(directory), "_kind": kind}
    if kind == "prepare":
        return {**verify_model(config["model"], Path(config["model_root"]),
                               device=config["device"]), "_kind": kind}
    if kind != "transcribe":
        raise ValueError("未知任务类型。")

    from api_transcribe import transcribe_api
    from transcribe import fetch_video, probe_video, transcribe_audio

    language = payload["language"]
    probe = None
    if payload["source_type"] == "url":
        cookies = Path(payload["cookies"]) if payload.get("cookies") else None
        probe = probe_video(payload["url"], directory, cookies)
        title, source_id = probe["title"], probe["source_id"]
        source = {"kind": "url", "value": payload["url"]}
    else:
        title, audio = payload["title"], Path(payload["audio"])
        source_id = file_identity(audio)
        source = {"kind": "path" if payload.get("original_path") else "upload",
                  "value": payload.get("original_path") or payload.get("original_name") or title}

    requested_model = config["model"] if config["backend"] == "local" else config["api_model"]
    redo = payload.get("redo", False)
    if not redo:
        record = completed_transcript(config["output_dir"], source_id, language,
                                      filename=config.get("_output_filename"))
        if record:
            return {"_kind": kind, "title": title, "text": record["text"], "method": record["method"],
                    "device": None, "_history": {"source_id": source_id, "language": language,
                        "backend": record["backend"], "model": record["model"],
                        "filename": config.get("_output_filename"), "decision": {"action": "skip", "record": record}},
                    "_completed_source": {"source_id": source_id, "source": source, "title": title,
                                          "language": language, "record": record}}
    decision = inspect_transcript(config["output_dir"], source_id, language, config["backend"],
                                  requested_model, title=title, filename=config.get("_output_filename"))
    if redo:
        decision = {**decision, "redo": True}
        if decision["action"] == "reuse":
            decision["action"] = "preserve"
    history = {"source_id": source_id, "language": language, "decision": decision,
               "filename": config.get("_output_filename")}
    progress = Progress.begin(config, source_id, source, title, language,
                              force_asr=bool(payload.get("force_asr") or redo), redo=redo)
    resumed_from = progress.position
    if progress.data["state"] == "ready":
        return {"_kind": kind, "title": title, "text": progress.text, "method": progress.data["method"],
                "device": None, "resumed_from": resumed_from, "_progress": progress.reference(),
                "_history": {**history, "backend": progress.data["backend"], "model": progress.data["model"]}}

    text = None
    if probe is not None:
        # An upgrade must actually run the larger model, even if subtitles exist.
        force_asr = payload.get("force_asr", False) or redo or decision["action"] == "upgrade" or progress.position > 0
        title, audio, text = fetch_video(payload["url"], directory, language, cookies, force_asr, probe=probe)

    method, device = "站内字幕", None
    actual_backend, actual_model = "subtitle", None
    if text is None:
        actual_backend, actual_model = config["backend"], requested_model
        if config["backend"] == "api":
            method = f"API · {config['api_model']}"
            text = transcribe_api(audio, language, config["api_base_url"], effective_api_key(config),
                                  config["api_model"], chunk_seconds=config["api_chunk_seconds"], progress=progress)
        else:
            from device_manager import resolve_device

            device = resolve_device(config["device"])
            if not device["ok"]:
                raise RuntimeError(" ".join(device["messages"]))
            selected = device["resolved_device"]
            method = f"本地 {config['model']} · {'GPU' if selected == 'cuda' else 'CPU'} {device['compute_type'].upper()}"
            text = transcribe_audio(audio, model_path(config["model"], config["model_root"],
                                                     directory=config.get("_model_dir")),
                                    language, model_name=config["model"], device=selected, progress=progress)
    if source["kind"] == "path" and file_identity(audio) != source_id:
        raise RuntimeError("本地文件在处理期间发生变化，未发布混合稿件；请重新提交。")
    progress.ready(text, method=method, backend=actual_backend, model=actual_model)
    return {"_kind": kind, "title": title, "text": text, "method": method, "device": device,
            "resumed_from": resumed_from, "_progress": progress.reference(),
            "_history": {**history, "backend": actual_backend, "model": actual_model}}


def finalize_result(result, config):
    """Runs under TaskManager's state lock, so cancellation cannot publish a result."""
    result = dict(result)
    kind = result.pop("_kind", None)
    if kind == "transcribe":
        history = result.pop("_history", None)
        progress = result.pop("_progress", None)
        completed_source = result.pop("_completed_source", None)
        if history is None:
            result["save"] = save_transcript(result["text"], result["title"], config["output_dir"])
        else:
            committed = commit_transcript(result["text"], result["title"], config["output_dir"],
                                          method=result["method"], **history)
            result.update(committed)
            if result["save"].get("action") in {"reused", "skipped"}:
                result["device"] = None
        if result["save"]["saved"]:
            try:
                if progress:
                    mark_completed(config["output_dir"], progress, result)
                if completed_source:
                    remember_completed(config["output_dir"], **completed_source)
            except (OSError, ValueError, KeyError) as error:
                result["save"]["warning"] = f"文字稿已保存；进度记录未更新：{error}。已有断点仍保留。"
    elif kind == "runtime_install":
        result = publish_runtime(result)
        refresh_cuda_environment()
    return result
