"""常驻 Tela worker 与 ComfyUI 显存的协调（v2.227）。

背景（本机实测，RTX 5090 Laptop 24G / 736x416x73 / lcm 6 步）：
  逐段 spawn  每段都要重载 11 GiB INT4 权重 + 13.9 GiB 文本编码器，冷启 131 s；
  常驻复用    同参数段 `engine=reused`，单段降到 26 s；
  park        让出显存后 22958 -> 10463 MiB（释放 12.5 GiB），引擎仍在进程里。

因此多段任务的总时长从 N×(加载+生成) 降到 (加载 + N×生成)。

设计约束（与工厂既有口径一致）：
  - 只在插件内部，不依赖启动脚本 / 环境变量；
  - 任何异常都关掉 worker 并回退到一次性 spawn，不让坏状态留在常驻进程里；
  - 渲染进行中绝不 park（park 只在 worker 空闲时生效）；
  - ComfyUI 申请显存时优先让 worker 让出，必要时直接关掉。
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from threading import Condition, Lock
from time import monotonic, sleep

logger = logging.getLogger(__name__)

_WORKER = None
_WORKER_LOCK = Lock()
_HOOK_INSTALLED = False
# ComfyUI 用这个魔数表示"把显存全清出来"
_FREE_EVERYTHING = 1e29
# v2.230: Tela 自己腾显存的窗口内（_release_vram），ComfyUI 的 unload_all_models 会
# 走到 free_memory(1e30)。此窗口里绝不能动 worker —— 它正是马上要用它的那个进程，
# 关掉等于又付一次 36 s 冷启。
_HOLD_WORKER = False


class hold_worker:
    """在 with 块内让 free_memory 钩子完全不去碰常驻 worker。"""

    def __enter__(self):
        global _HOLD_WORKER
        self._previous = _HOLD_WORKER
        _HOLD_WORKER = True
        return self

    def __exit__(self, *exc_info):
        global _HOLD_WORKER
        _HOLD_WORKER = self._previous
        return False



def worker_script() -> Path:
    return Path(__file__).resolve().with_name("latent_worker.py")


class WorkerUnavailable(RuntimeError):
    """worker 在提交任何渲染之前就没起来（调用方据此回退一次性 spawn）。"""


class ResidentWorker:
    def __init__(self, key):
        self.key = key
        self.process = None
        self._directory = None
        self._response = None
        self._log_path = None
        self._log_offset = 0
        self._state = Condition()
        self._busy = False
        self._pending_stop = False

    # ---------------- 进程 ----------------

    def _start(self, env, cwd):
        from .process import _terminate_process_tree

        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        try:
            self._directory = tempfile.TemporaryDirectory(prefix="bsai-tela-worker-")
            root = Path(self._directory.name)
            self._response = root / "response.json"
            self._log_path = root / "worker.log"
            self._log_offset = 0
            with self._log_path.open("wb") as log:
                self.process = subprocess.Popen(
                    [sys.executable, str(worker_script()), "--worker"],
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    encoding="utf-8", env=env, cwd=str(root), **flags,
                )
        except OSError as error:
            if self.process is not None:
                _terminate_process_tree(self.process)
            self.process = None
            if self._directory is not None:
                with suppress(OSError):
                    self._directory.cleanup()
                self._directory = None
            raise WorkerUnavailable(str(error)) from error
        logger.info("[H3-Tela] 常驻 worker 已启动 pid=%s", self.process.pid)

    def _send(self, operation, **payload):
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("常驻 worker 不在运行")
        self._response.unlink(missing_ok=True)
        message = dict(operation=operation, response=str(self._response), **payload)
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _wait(self, tick, deadline=None):
        while True:
            tick()
            if self._response.is_file():
                result = json.loads(self._response.read_text(encoding="utf-8"))
                if not result.get("ok"):
                    raise RuntimeError(result.get("message") or "Tela worker 报告失败")
                return
            if self.process.poll() is not None:
                raise RuntimeError(f"Tela worker 退出，rc={self.process.returncode}")
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Tela worker 未确认让出显存")
            sleep(0.10)

    def _copy_log(self, target):
        if self._log_path is None:
            return
        with self._log_path.open("rb") as source:
            source.seek(self._log_offset)
            chunk = source.read()
            self._log_offset = source.tell()
        target.write(chunk)
        target.flush()

    def _close(self):
        from .process import _terminate_process_tree

        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._send("stop")
                    process.wait(timeout=3)
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    _terminate_process_tree(process)
            if process.poll() is None:
                _terminate_process_tree(process)
            with suppress(OSError):
                process.stdin.close()
            logger.info("[H3-Tela] 常驻 worker 已释放 pid=%s", process.pid)
        finally:
            self.process = None
            self._response = None
            self._log_path = None
            if self._directory is not None:
                with suppress(OSError):
                    self._directory.cleanup()
                self._directory = None

    # ---------------- 状态 ----------------

    def _claim(self, *, wait: bool):
        with self._state:
            if not wait and self._busy:
                return False
            self._state.wait_for(lambda: not self._busy)
            self._busy = True
            return True

    def _finish(self):
        with self._state:
            if not self._pending_stop:
                self._busy = False
                self._state.notify_all()
                return
        try:
            self._close()
        finally:
            with self._state:
                self._pending_stop = False
                self._busy = False
                self._state.notify_all()

    # ---------------- 对外 ----------------

    def run(self, config, output: Path, check_interrupted, description, *,
            env, cwd, progress_file=None, preview_file=None, on_progress=None, on_media=None):
        from .process import _emit_tela_summary, _read_progress

        self._claim(wait=True)
        log_path = output.with_suffix(".log")
        try:
            check_interrupted()
            if self.process is not None and self.process.poll() is not None:
                self._close()
            if self.process is None:
                self._start(env, cwd)
            with log_path.open("wb") as log:
                last_reported = None
                sequence = 0

                def update():
                    nonlocal last_reported, sequence
                    check_interrupted()
                    self._copy_log(log)
                    last_reported = _read_progress(progress_file, last_reported, on_progress)
                    # 工厂链路不走实时预览，preview_file 恒为 None
                    sequence = 0

                self._send("render", config=str(config), output=str(output))
                try:
                    self._wait(update)
                    self._copy_log(log)
                except BaseException:
                    self._copy_log(log)
                    raise
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError(f"Tela 未产出{description}。日志: {log_path}")
        except (RuntimeError, OSError) as error:
            if isinstance(error, WorkerUnavailable):
                raise
            self._close()
            raise RuntimeError(f"Tela 未能产出{description}。日志: {log_path}\n{error}") from error
        except BaseException:
            self._close()
            raise
        finally:
            _emit_tela_summary(log_path)
            self._finish()

    def release_for_pressure(self, free_bytes, required, *, close=False):
        if not self._claim(wait=False):
            return
        started = monotonic()
        try:
            if self.process is None:
                return
            if close:
                self._close()
                return
            # 1e29/1e30 是 ComfyUI 的"全清"惯例，只表示尽可能让出，不代表要销毁进程。
            unbounded = required >= _FREE_EVERYTHING
            if free_bytes() >= required:
                return
            pid = self.process.pid
            logger.info("[H3-Tela] 让常驻 worker 让出显存 pid=%s（需 %.0f MiB）", pid, required / 2**20)
            self._send("park")
            self._wait(lambda: None, monotonic() + 15)
            after = free_bytes()
            logger.info("[H3-Tela] park 完成 pid=%s 用时 %.2fs，空闲 %.0f MiB",
                        pid, monotonic() - started, after / 2**20)
            if not unbounded and after < required:
                logger.info("[H3-Tela] park 后仍不够，关闭 worker")
                self._close()
        except (RuntimeError, OSError, ValueError, TimeoutError):
            logger.warning("[H3-Tela] park 失败，关闭 worker 回退一次性", exc_info=True)
            self._close()
        finally:
            self._finish()

    def request_stop(self):
        with self._state:
            self._pending_stop = True
            if self._busy:
                return
            self._busy = True
        self._finish()


def release_worker():
    global _WORKER
    with _WORKER_LOCK:
        worker = _WORKER
    if worker is not None:
        worker.request_stop()


atexit.register(release_worker)


def install_memory_hook(model_management):
    """挂住 ComfyUI 的 free_memory：它要显存时先让 Tela worker park。"""
    global _HOOK_INSTALLED

    original = getattr(model_management, "free_memory", None)
    if original is None:
        return False
    if getattr(original, "_bsai_tela_memory_hook", False):
        _HOOK_INSTALLED = True
        return True

    def free_memory(memory_required, device, *args, **kwargs):
        result = original(memory_required, device, *args, **kwargs)
        if _HOLD_WORKER:
            # v2.230: Tela 自己正在腾显存，worker 是即将复用的那个进程，不能动。
            return result
        worker = _WORKER
        if worker is not None:
            try:
                worker.release_for_pressure(
                    lambda: model_management.get_free_memory(device),
                    float(memory_required), close=False,
                )
            except Exception:  # noqa: BLE001 - 释放显存不能把 ComfyUI 打挂
                logger.debug("[H3-Tela] free_memory hook 内 park 失败", exc_info=True)
        return result

    free_memory._bsai_tela_memory_hook = True
    model_management.free_memory = free_memory
    _HOOK_INSTALLED = True
    return True


def resident_worker(*, key):
    """取（必要时创建）常驻 worker。调用方保证已 install_memory_hook。"""
    global _WORKER
    with _WORKER_LOCK:
        worker = _WORKER
        if worker is None or worker.key != key:
            if worker is not None:
                worker.request_stop()
            worker = _WORKER = ResidentWorker(key)
        return worker


def try_render(config, output: Path, check_interrupted, description, *,
               env, cwd, key, progress_file=None, preview_file=None, on_progress=None, on_media=None):
    """尝试走常驻；worker 起不来时返回 False 让调用方回退一次性 spawn。"""
    worker = resident_worker(key=key)
    try:
        worker.run(config, output, check_interrupted, description,
                   env=env, cwd=cwd, progress_file=progress_file, preview_file=preview_file,
                   on_progress=on_progress, on_media=on_media)
    except WorkerUnavailable as error:
        logger.warning("[H3-Tela] 常驻 worker 起不来，回退一次性：%s", error)
        return False
    return True
