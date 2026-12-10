"""Subprocess plumbing for the vendored Tela runtime.

Taken from ComfyUI-Mie-Tela/backend.py (process side only): task directories,
VRAM release, log/progress streaming and the "did it produce an output" check.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from base64 import b64decode
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import sleep
from uuid import uuid4

logger = logging.getLogger(__name__)

TELA_SUMMARY_PREFIXES = (
    "render_settings ", "context_window ", "context_window_prompts ",
    "dit_load ", "dit_stream ", "stages ", "decode video_vae:", "render ·", "[tela:perf]",
)


def create_task_subdirectory(root: Path, prefix: str) -> Path:
    directory = root / f"{prefix}{uuid4().hex[:16]}"
    directory.mkdir(mode=0o700)
    return directory


def allocate_task_directory(prefix: str, temporary: str | Path, output: str | Path) -> Path:
    errors = []
    for root in (Path(temporary), Path(output) / "_h3_tela_temp"):
        try:
            root.mkdir(parents=True, exist_ok=True)
            return create_task_subdirectory(root.absolute(), prefix)
        except OSError as error:
            errors.append(f"{root}: {error}")
    raise OSError("无法创建 Tela 任务目录。" + " | ".join(errors))


def allocate_comfy_task_directory(prefix: str) -> Path:
    import folder_paths

    return allocate_task_directory(prefix, folder_paths.get_temp_directory(), folder_paths.get_output_directory())


@contextmanager
def temporary_inputs(prefix: str, *, parent: Path | None = None):
    work = allocate_comfy_task_directory(prefix) if parent is None else create_task_subdirectory(parent, prefix)
    try:
        yield work
    finally:
        # Windows 子进程退出后可能短暂占用工作目录
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, None):
            try:
                shutil.rmtree(work)
                break
            except FileNotFoundError:
                break
            except OSError as error:
                if delay is None or getattr(error, "winerror", None) not in (5, 32):
                    logger.warning("无法清理 Tela 输入目录 %s: %s", work, error)
                    break
                sleep(delay)


def prepare_vram_for_subprocess(model_management) -> None:
    model_management.throw_exception_if_processing_interrupted()
    gc.collect()
    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache()


def make_comfy_progress_callback(ignore_preview_limit=False):
    try:
        from comfy_api.latest import ComfyAPISync

        api = ComfyAPISync()
    except Exception:
        return None

    warned = False

    def report(value: int, total: int, *, image=None) -> None:
        nonlocal warned
        try:
            if image is None:
                api.execution.set_progress(value, total)
            elif ignore_preview_limit:
                api.execution.set_progress(value, total, preview_image=image, ignore_size_limit=True)
            else:
                api.execution.set_progress(value, total, preview_image=image)
        except Exception as error:
            if image is not None and not warned:
                logger.warning("ComfyUI 无法显示 Tela 实时预览: %s", error)
                warned = True

    return report


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, check=False,
        )
    elif hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def _read_progress(progress_file: Path | None, last_reported, on_progress):
    if progress_file is None or on_progress is None or not progress_file.is_file():
        return last_reported
    try:
        payload = json.loads(progress_file.read_text(encoding="utf-8"))
        current = (int(payload["value"]), int(payload["max"]))
    except (OSError, ValueError, KeyError, TypeError):
        return last_reported
    if current != last_reported and current[1] > 0:
        on_progress(*current)
        return current
    return last_reported


def _read_live_preview(preview_file, last_sequence, current, on_progress, on_media=None):
    if preview_file is None or on_progress is None:
        return last_sequence
    from PIL import Image

    try:
        payload = json.loads(preview_file.read_text(encoding="ascii"))
        sequence = int(payload["sequence"])
        if sequence <= last_sequence:
            return last_sequence
        pair = int(payload["value"]), int(payload["max"])
        if current and current[1] > 0:
            pair = (max(current[0], pair[0]), current[1]) if current[1] == pair[1] else current
        if on_media is None or not on_media(payload):
            with Image.open(BytesIO(b64decode(payload["jpeg"]))) as image:
                on_progress(*pair, image=image.copy())
    except (OSError, ValueError, KeyError, TypeError):
        return last_sequence
    return sequence


def run_output_process(
    command, output: Path, check_interrupted, description: str,
    *, progress_file: Path | None = None, preview_file: Path | None = None, on_progress=None, on_media=None,
    env=None, cwd=None,
) -> None:
    log_path = output.with_suffix(".log")
    check_interrupted()
    last_reported = None
    last_sequence = 0
    popen_kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=env, cwd=cwd, **popen_kwargs,
        )
        try:
            while process.poll() is None:
                check_interrupted()
                last_reported = _read_progress(progress_file, last_reported, on_progress)
                last_sequence = _read_live_preview(preview_file, last_sequence, last_reported, on_progress, on_media)
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
            last_reported = _read_progress(progress_file, last_reported, on_progress)
        finally:
            if process.poll() is None:
                _terminate_process_tree(process)

    _emit_tela_summary(log_path)
    if process.returncode or not output.is_file() or not output.stat().st_size:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 8192))
            tail = log.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Tela 未产出{description} (exit {process.returncode})。日志: {log_path}\n{tail}")


def _emit_tela_summary(log_path: Path) -> None:
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for raw_line in log:
                line = raw_line.strip()
                if line.startswith(("[tela:perf:warn]", "tela: context windowing enabled")):
                    logger.warning("[H3-Tela] %s", line)
                elif line.startswith(TELA_SUMMARY_PREFIXES):
                    logger.info("[H3-Tela] %s", line)
                elif line.startswith("window_step "):
                    logger.debug("[H3-Tela] %s", line)
    except OSError:
        return
    logger.debug("[H3-Tela] 进程日志保留在 %s", log_path)