"""Locate, verify and describe the native Tela runtime.

Vendored into the BSAI H3 Film Factory so the Tela render tier no longer needs
the ComfyUI-Mie-Tela plugin to be installed. The runtime is a plain folder that
contains one or more ``tela-vX.Y.Z-*`` releases:

    <install_root>\\tela_runtime\\tela-v0.5.18-cu134\\bin\\tela.exe
                                                  \\bin\\h3.dll
                                                  \\assets\\qwen2-tokenizer

Resolution order:
    1. ``TELA_EXECUTABLE`` (explicit file)
    2. ``BSAI_TELA_RUNTIME`` / ``TELA_RUNTIME_DIR`` (folder with release subdirs)
    3. ``<install root>\\tela_runtime`` (default, outside custom_nodes)
    4. ``custom_nodes\\ComfyUI-Mie-Tela\\.runtime`` (legacy, before migration)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

SUPPORTED_H3_ABIS = (2, 4, 5)
EXE_NAME = "tela.exe" if sys.platform == "win32" else "tela"
# v0.5.20 起上游把产品名从 h3 改为 tela：h3.dll/libh3.so 改名为 tela.dll/libtela.so，
# 导出符号前缀也从 h3_ 改为 tela_。两个名字都要认，否则新版本会报"库不存在"。
LIB_NAMES = ("h3.dll", "tela.dll") if sys.platform == "win32" else ("libh3.so", "libtela.so")
LIB_NAME = LIB_NAMES[0]
VERSION_RE = re.compile(r"sfumato tela (\S+) \(abi v(\d+)\)")


def factory_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def runtime_home() -> Path:
    """默认运行时目录：相对本包位置推导，不写死任何盘符或安装路径。

    factory_dir() = <install root>\\ComfyUI\\custom_nodes\\BSAI-ComfyUI-H3-Film-Factory
    -> parents[2] = <install root>，再拼 tela_runtime。
    升级到 v45 / 换盘 / 改目录名都不影响；只要整个安装根整体搬走即可。
    """
    configured = os.environ.get("BSAI_TELA_RUNTIME") or os.environ.get("TELA_RUNTIME_DIR")
    if configured:
        return Path(configured).expanduser()
    return factory_dir().parents[2] / "tela_runtime"


def runtime_homes():
    """按优先级列出所有候选运行时根目录（全部由 __file__ 推导或环境变量给出）。"""
    homes = [runtime_home()]
    configured = os.environ.get("BSAI_TELA_RUNTIME") or os.environ.get("TELA_RUNTIME_DIR")
    if not configured:
        try:
            here = factory_dir()
            # 兼容被塞进 ComfyUI 目录内的布局：<install root>\ComfyUI\tela_runtime
            homes.append(here.parents[1] / "tela_runtime")
            # 兼容直接放在 custom_nodes 旁边的布局
            homes.append(here.parent / "tela_runtime")
        except IndexError:
            pass
    homes.append(legacy_runtime_home())
    unique = []
    for home in homes:
        if home not in unique:
            unique.append(home)
    return unique


def legacy_runtime_home() -> Path:
    return factory_dir().parent / "ComfyUI-Mie-Tela" / ".runtime"


def _version_key(name: str):
    found = re.search(r"v?(\d+)\.(\d+)\.(\d+)", name)
    if not found:
        return (0, 0, 0)
    return tuple(int(part) for part in found.groups())


def candidate_executables():
    """Yield every plausible tela executable, newest release first."""
    seen = set()
    homes = runtime_homes()
    for home in homes:
        if not home.is_dir():
            continue
        releases = sorted((p for p in home.iterdir() if p.is_dir()), key=lambda p: _version_key(p.name), reverse=True)
        for release in releases:
            for path in (release / "bin" / EXE_NAME, release / EXE_NAME):
                if path.is_file() and path not in seen:
                    seen.add(path)
                    yield path
    for home in homes:
        direct = home / EXE_NAME
        if direct.is_file() and direct not in seen:
            yield direct


def _run(cmd, timeout):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=flags)


@lru_cache(maxsize=32)
def manual_runtime_identity(executable: str, _mtime_ns: int, _size: int):
    try:
        result = _run([executable, "--version"], 5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = VERSION_RE.fullmatch(result.stdout.strip())
    if not result.returncode and match:
        return match[1], int(match[2])
    return None


def executable_identity(executable: Path):
    stat = executable.stat()
    return manual_runtime_identity(str(executable), stat.st_mtime_ns, stat.st_size)


def find_executable() -> Path:
    configured = os.environ.get("TELA_EXECUTABLE")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"TELA_EXECUTABLE points to a missing file: {path}")
        return _require_supported(path)

    tried = []
    for candidate in candidate_executables():
        try:
            return _require_supported(candidate)
        except RuntimeError as error:
            tried.append(str(error))
    detail = ("；" + " | ".join(tried[-3:])) if tried else ""
    raise FileNotFoundError(
        "找不到可用的 Tela 运行时。默认位置 "
        f"{runtime_home()}（需要形如 tela-v0.5.18-cu134\\bin\\tela.exe 的目录），"
        "也可以用环境变量 BSAI_TELA_RUNTIME / TELA_EXECUTABLE 指定。" + detail
    )


def _require_supported(executable: Path) -> Path:
    identity = executable_identity(executable)
    if identity is None:
        raise RuntimeError(f"无法识别 Tela 运行时版本: {executable}")
    version, abi = identity
    if abi not in SUPPORTED_H3_ABIS:
        raise RuntimeError(f"Tela v{version} 的 H3 ABI {abi} 不受支持（支持 2/4/5）: {executable}")
    return executable


def runtime_root(executable: Path) -> Path:
    adjacent = executable.parent
    if (adjacent / "assets").is_dir():
        return adjacent
    if adjacent.name.lower() != "bin" and any(executable.with_name(name).is_file() for name in LIB_NAMES):
        return adjacent
    return adjacent.parent


def find_h3_library(executable: Path) -> Path:
    if sys.platform == "win32":
        candidates = tuple(executable.with_name(name) for name in LIB_NAMES)
    else:
        candidates = tuple(runtime_root(executable) / "lib" / name for name in LIB_NAMES) + tuple(
            executable.with_name(name) for name in LIB_NAMES
        )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Tela 的 H3 库不存在，检查过: " + ", ".join(str(path) for path in candidates)
    )


def tokenizer_root(executable: Path) -> Path:
    return runtime_root(executable) / "assets" / "qwen2-tokenizer"


def tela_subprocess_env(executable: Path, *, library: Path | None = None):
    if sys.platform != "linux":
        return None
    if library is None:
        try:
            library = find_h3_library(executable)
        except FileNotFoundError:
            return None
    directory = str(library.parent)
    inherited = os.environ.get("LD_LIBRARY_PATH", "")
    paths = [item for item in inherited.split(":") if item and item != directory]
    return {**os.environ, "LD_LIBRARY_PATH": ":".join([directory, *paths])}


def runtime_cache_key():
    try:
        executable = find_executable()
        signature = (str(executable), executable.stat().st_mtime_ns)
    except (OSError, RuntimeError):
        return None
    try:
        library = find_h3_library(executable)
        return (*signature, str(library), library.stat().st_mtime_ns)
    except OSError:
        return signature


def runtime_info() -> dict:
    """Small dict for logs / readiness checks."""
    try:
        executable = find_executable()
    except (OSError, RuntimeError) as error:
        return {"ready": False, "error": str(error), "home": str(runtime_home())}
    identity = executable_identity(executable) or ("?", 0)
    return {
        "ready": True,
        "executable": str(executable),
        "version": identity[0],
        "abi": identity[1],
        "library": str(find_h3_library(executable)),
        "tokenizer": str(tokenizer_root(executable)),
        "home": str(runtime_home()),
    }