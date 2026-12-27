"""Tela 运行时自动更新（v2.216, 2026-12-22）

目标：让 ``<install root>\\tela_runtime`` 与上游 ``sfumato-ai/tela`` 官方 release
保持同步，并顺带记录社区（ComfyUI-Mie-Tela）推荐的版本作为对照。

设计约束（与工厂既有口径一致）：
  * 全部逻辑留在插件内部，不碰启动器 / 计划任务 / 环境变量口径。
  * 只从官方 release 下载二进制，镜像只做 URL 前缀代理，SHA-256 仍按官方值校验。
  * 安装原子化：先落到 ``tela_runtime/.staging``，自检通过才 rename 进正式目录，
    半成品永远不会被 ``runtime.candidate_executables()`` 选中。
  * 装完必须过 ABI 闸门（``--version`` + 结构体尺寸校验），失败进 ``.quarantine``，
    这就是 0.5.20 那次 h3.dll->tela.dll 改名事故的防复现手段。
  * 渲染中不改版本：检测到 tela 进程在跑就推迟。

状态与配置都落在 ``tela_runtime`` 下（不在 C 盘模型目录，也不是环境变量）：
  ``auto_update.json``         用户可改的配置（开关/周期/保留数/通道/镜像）
  ``auto_update_state.json``   运行状态（上次检查、结果、社区推荐、失败记录）
  ``auto_update.log``          滚动日志（超过 2MB 自动截断）
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import runtime

REPO = "sfumato-ai/tela"
COMMUNITY_REPO = "MieMieeeee/ComfyUI-Mie-Tela"
API = "https://api.github.com/repos/{repo}/releases"
MIRRORS = (
    "https://hk.gh-proxy.com/https://github.com/",
    "https://ghfast.top/https://github.com/",
    "https://github.com/",
)
UA = {"User-Agent": "BSAI-H3-Film-Factory-tela-updater/1.0",
      "Accept": "application/vnd.github+json"}

DEFAULT_CONFIG = {
    "enabled": True,
    # 距上次成功检查超过这么多小时就再查一次；ComfyUI 常开时等价于"每天一次"
    "interval_hours": 24,
    # 启动后延迟多少秒做第一次检查（避开 ComfyUI 启动/首次加载模型的高峰）
    "startup_delay_seconds": 180,
    # 只有 enabled=true 且发现更新时才真正下载安装
    "auto_install": True,
    # 保留最近几个版本（含当前），用于回滚
    "keep_versions": 2,
    # stable: 跳过 prerelease；any: 连 prerelease 一起收
    "channel": "stable",
    # 有 tela 进程在跑时，推迟多少秒再试
    "defer_when_busy_seconds": 600,
    "mirrors": list(MIRRORS),
}

VERSION_RE = re.compile(r"sfumato tela (\d+\.\d+\.\d+)\b")


# --------------------------------------------------------------------------- #
# 基础 IO                                                                      #
# --------------------------------------------------------------------------- #
def home() -> Path:
    return runtime.runtime_home()


def config_path() -> Path:
    return home() / "auto_update.json"


def state_path() -> Path:
    return home() / "auto_update_state.json"


def log_path() -> Path:
    return home() / "auto_update.log"


_LOG_LOCK = threading.Lock()


def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(f"[tela:autoupdate] {message}", flush=True)
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK:
            if path.is_file() and path.stat().st_size > 2 * 1024 * 1024:
                keep = path.read_text(encoding="utf-8", errors="replace")[-512 * 1024:]
                path.write_text("... (截断)\n" + keep, encoding="utf-8")
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except OSError:
        pass


def read_json(path: Path, default):
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else default
    except (OSError, ValueError):
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_config() -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(read_json(config_path(), {}))
    # 首次运行把默认配置落盘，方便用户直接改
    if not config_path().is_file():
        try:
            write_json(config_path(), config)
        except OSError:
            pass
    return config


def load_state() -> dict:
    return read_json(state_path(), {})


def save_state(**updates) -> dict:
    state = load_state()
    state.update(updates)
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        write_json(state_path(), state)
    except OSError as error:
        log(f"状态写入失败: {error}")
    return state


# --------------------------------------------------------------------------- #
# 版本与平台                                                                   #
# --------------------------------------------------------------------------- #
def vkey(text: str):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text))
    return tuple(int(p) for p in match.groups()) if match else (0, 0, 0)


def installed_versions() -> list:
    """已安装且可用的运行时版本（目录名 -> 版本元组）。"""
    root = home()
    if not root.is_dir():
        return []
    out = []
    for entry in root.iterdir():
        if entry.is_dir() and entry.name.startswith("tela-v") and (entry / "bin").is_dir():
            out.append((vkey(entry.name), entry.name))
    return sorted(out, reverse=True)


def detect_cuda_tag() -> str:
    """按驱动支持的 CUDA 版本选 release 变体：>=13.0 用 cu134，>=12.8 用 cu128。"""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout or "")
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
            if (major, minor) >= (13, 0):
                return "cu134"
            if (major, minor) >= (12, 8):
                return "cu128"
    except (OSError, subprocess.SubprocessError):
        pass
    return "cu134"


def platform_asset_name(cuda: str) -> str:
    if os.name == "nt":
        return f"tela-windows-x86_64-{cuda}.zip"
    return f"tela-linux-x86_64-{cuda}.tar.gz"


def tela_busy() -> bool:
    """有 tela 进程在跑（正在渲染）就不动磁盘。"""
    if os.name != "nt":
        try:
            result = subprocess.run(["pgrep", "-x", "tela"], capture_output=True, timeout=5)
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq tela.exe", "/NH"],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        return "tela.exe" in (result.stdout or "").lower()
    except (OSError, subprocess.SubprocessError):
        return False


# --------------------------------------------------------------------------- #
# 远端探测（官方 + 社区）                                                       #
# --------------------------------------------------------------------------- #
def _get(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    """带短退避重试的 GET。

    经镜像/代理时经常遇到 http.client.IncompleteRead（响应体被截断），它不属于
    URLError/HTTPError，原先会让当天检查直接判失败。这里统一重试，仍失败才抛。
    """
    attempts = max(1, int(retries))
    last_error: Exception | None = None
    for index in range(attempts):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:  # 瞬时网络错误一律重试
            last_error = error
            if index + 1 < attempts:
                time.sleep(1.5 * (index + 1))
    raise last_error if last_error is not None else RuntimeError(f"GET 失败: {url}")


def _get_json(url: str, timeout: int = 25):
    return json.loads(_get(url, timeout).decode("utf-8", errors="replace"))


def _latest_tag_by_redirect(repo: str) -> str | None:
    """API 被限流时的兜底：读 releases/latest 的 302 Location。"""
    url = f"https://github.com/{repo}/releases/latest"
    request = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(request, timeout=20)
    except urllib.error.HTTPError as error:
        location = error.headers.get("Location", "")
        match = re.search(r"/tag/(v?[\w.\-]+)$", location)
        if match:
            return match.group(1)
    return None


def fetch_latest(channel: str = "stable") -> dict:
    """返回 {'tag', 'version', 'assets': {name: {url, sha256}}, 'source'}。"""
    errors = []
    releases = []
    try:
        releases = _get_json(API.format(repo=REPO) + "?per_page=15")
    except (urllib.error.URLError, urllib.error.HTTPError, http.client.HTTPException,
            ValueError, TimeoutError, OSError) as error:
        errors.append(f"API: {error}")

    if isinstance(releases, list) and releases:
        for release in releases:
            if not isinstance(release, dict):
                continue
            if release.get("draft"):
                continue
            if channel == "stable" and release.get("prerelease"):
                continue
            tag = release.get("tag_name") or ""
            assets = {}
            for asset in release.get("assets") or []:
                name = asset.get("name") or ""
                digest = (asset.get("digest") or "").replace("sha256:", "").lower()
                assets[name] = {"url": asset.get("browser_download_url") or "",
                                "sha256": digest,
                                "size": int(asset.get("size") or 0)}
            if assets:
                return {"tag": tag, "version": vkey(tag), "assets": assets, "source": "api"}

    tag = _latest_tag_by_redirect(REPO)
    if tag:
        return {"tag": tag, "version": vkey(tag), "assets": {}, "source": "redirect",
                "note": "API 不可用，资产需按 release 页命名规则拼"}

    raise RuntimeError("无法获取上游最新版本：" + ("; ".join(errors) or "无响应"))


def fetch_community_hint() -> dict:
    """社区插件（Mie-Tela）的适配进度 —— 只做信息对照，绝不采信其二进制。

    该仓库没有正式 release，所以降级顺序是 releases -> tags -> README。
    README 里 ``tela v0.5.24`` 这种写法就是社区当前适配到的引擎版本。
    """
    info = {"repo": COMMUNITY_REPO}
    try:
        releases = _get_json(API.format(repo=COMMUNITY_REPO) + "?per_page=3")
        for release in releases or []:
            if not release.get("draft"):
                info["version"] = release.get("tag_name") or ""
                body = (release.get("body") or "")[:4000]
                found = re.findall(r"tela\s*v?(\d+\.\d+\.\d+)", body, flags=re.I)
                if found:
                    info["tela"] = max(found, key=vkey)
                break
    except Exception:
        pass

    if not info.get("version"):
        try:
            tags = _get_json(f"https://api.github.com/repos/{COMMUNITY_REPO}/tags?per_page=5")
            if tags:
                info["version"] = tags[0].get("name") or ""
        except Exception:
            pass

    if not info.get("tela"):
        try:
            readme = _get_json(f"https://api.github.com/repos/{COMMUNITY_REPO}/readme")
            import base64
            text = base64.b64decode(readme.get("content") or "").decode("utf-8", errors="replace")
            found = re.findall(r"tela\s*v?(\d+\.\d+\.\d+)", text, flags=re.I)
            if found:
                info["tela"] = max(found, key=vkey)
        except Exception as error:
            info["error"] = str(error)[:120]
    return info


def fetch_upstream_ahead(installed_tag: str) -> dict:
    """官方默认分支相对最新 tag 领先多少提交 —— 用来回答"tag 之外还有没有新东西"。

    上游 12/21 的 ``--extend`` / ``--prefix-noise`` 就属于这种未打 tag 的提交，
    只靠 releases API 是看不见的。
    """
    out = {"installed_tag": installed_tag}
    try:
        repo = _get_json(f"https://api.github.com/repos/{REPO}")
        branch = repo.get("default_branch") or "main"
        compare = _get_json(f"https://api.github.com/repos/{REPO}/compare/{installed_tag}...{branch}")
        out["branch"] = branch
        out["ahead_by"] = int(compare.get("ahead_by") or 0)
        commits = compare.get("commits") or []
        out["head_commit"] = (commits[-1].get("commit", {}).get("message") or "").splitlines()[0][:90] \
            if commits else ""
        out["head_date"] = (commits[-1].get("commit", {}).get("author", {}).get("date") or "")[:10] \
            if commits else ""
        out["subjects"] = [(c.get("commit", {}).get("message") or "").splitlines()[0][:80]
                           for c in commits[-5:]]
    except Exception as error:
        out["error"] = str(error)[:120]
    return out


def asset_sha256(asset: dict, asset_name: str) -> str:
    if asset.get("sha256"):
        return asset["sha256"]
    return ""


def fetch_sums(tag: str) -> dict:
    """没有 per-asset digest 时，从 release 的 SHA256SUMS.txt 取。"""
    url = f"https://github.com/{REPO}/releases/download/{tag}/SHA256SUMS.txt"
    try:
        text = _get(url).decode("utf-8", errors="replace")
    except Exception:
        return {}
    sums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[-1].lstrip("*")] = parts[0].lower()
    return sums


# --------------------------------------------------------------------------- #
# 下载与安装                                                                   #
# --------------------------------------------------------------------------- #
def _download_once(url: str, dst: Path, timeout: int = 1800) -> None:
    """优先 aria2c（多线程 + 续传），没有就用 urllib 分块。

    ``--file-allocation=none`` 是关键：aria2c 默认预分配会把文件提前撑到完整大小，
    看起来"下完了"其实只有几块，后面的 SHA/大小校验会给出莫名其妙的失败。
    """
    aria = shutil.which("aria2c")
    if aria:
        result = subprocess.run([aria, "-x", "8", "-s", "8", "-k", "4M",
                                 "--file-allocation=none", "--allow-overwrite=true",
                                 "--timeout=30", "--connect-timeout=15", "--max-tries=3",
                                 "--retry-wait=3", "--lowest-speed-limit=256K",
                                 "--console-log-level=warn", "--summary-interval=0",
                                 "-d", str(dst.parent), "-o", dst.name, url],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if result.returncode == 0 and dst.is_file():
            return
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise RuntimeError(f"aria2c rc={result.returncode} {(detail[-1] if detail else '')[:100]}")

    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=120) as response, dst.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1 << 20)


def download_asset(tag: str, asset_name: str, mirrors, expected_sha: str = "",
                   expected_size: int = 0) -> Path:
    staging = home() / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    dst = staging / asset_name
    if dst.exists():
        dst.unlink(missing_ok=True)

    path = f"{REPO}/releases/download/{tag}/{asset_name}"
    last = None
    for mirror in mirrors or MIRRORS:
        url = mirror + path if mirror.endswith("/") else mirror + "/" + path
        try:
            log(f"下载 {asset_name} ← {url.split('//')[1][:48]}…")
            _download_once(url, dst)
            # 先比大小（秒级），再算哈希（462MB 约 1s），任何不符立刻换镜像
            if expected_size and dst.stat().st_size != expected_size:
                raise RuntimeError(f"大小不符 {dst.stat().st_size} != {expected_size}")
            if expected_sha:
                digest = hashlib.sha256()
                with dst.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
                actual = digest.hexdigest()
                if actual != expected_sha:
                    raise RuntimeError(f"SHA256 不匹配 (got {actual[:12]}…)")
            log(f"下载完成 {dst.stat().st_size / 1e6:.1f} MB")
            return dst
        except Exception as error:
            last = error
            dst.unlink(missing_ok=True)
            log(f"镜像失败: {error}")
    raise RuntimeError(f"所有镜像都失败: {last}")


def _safe_extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                dest = (target / member).resolve()
                if not str(dest).startswith(str(root)):
                    raise RuntimeError(f"压缩包路径越界: {member}")
            bundle.extractall(target)
        return
    with tarfile.open(archive, "r:*") as bundle:
        for member in bundle.getmembers():
            dest = (target / member.name).resolve()
            if not str(dest).startswith(str(root)):
                raise RuntimeError(f"压缩包路径越界: {member.name}")
        bundle.extractall(target)


def verify_runtime(version_dir: Path) -> dict:
    """ABI 闸门：--version 能解析 + 结构体尺寸对得上。不需要模型，秒级。"""
    exe = version_dir / "bin" / runtime.EXE_NAME
    if not exe.is_file():
        raise RuntimeError(f"缺少可执行文件 {exe}")
    identity = runtime.executable_identity(exe)
    if identity is None:
        raise RuntimeError("--version 输出无法解析")
    version, abi = identity
    if abi not in runtime.SUPPORTED_H3_ABIS:
        raise RuntimeError(f"H3 ABI {abi} 不受支持（支持 {runtime.SUPPORTED_H3_ABIS}）")

    library = runtime.find_h3_library(exe)
    worker = Path(__file__).with_name("latent_worker.py")
    result = subprocess.run([sys.executable, str(worker), "--verify-abi", str(library)],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if result.returncode != 0:
        raise RuntimeError(f"结构体校验失败: {(result.stderr or result.stdout).strip()[:200]}")
    reported = (result.stdout or "").strip().splitlines()
    if reported and reported[-1].strip() != str(abi):
        raise RuntimeError(f"结构体校验 ABI {reported[-1].strip()} != --version ABI {abi}")
    return {"version": version, "abi": abi, "library": str(library)}


def _move_dir(src: Path, dst: Path, retries: int = 2, delay: float = 1.0) -> None:
    """目录搬家，带重试。

    Windows 上刚解压出来的 tela.exe / tela.dll 常被杀软实时扫描占用，
    ``os.replace`` / ``os.rename`` 会直接 WinError 5（拒绝访问）。
    短退避重试给瞬时占用一个机会；仍失败就用 ``shutil.move`` 的
    copytree+rmtree 兜底（NVMe 上复制 1.2GB 约 1s，比长等更划算）。
    """
    last = None
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except OSError as error:
            last = error
            time.sleep(delay * (attempt + 1))
    try:
        shutil.move(str(src), str(dst))
        return
    except Exception as error:
        raise RuntimeError(f"移动目录失败: {last} / 兜底: {error}") from error


def install(tag: str, asset_name: str, sha: str = "", mirrors=None, size: int = 0) -> dict:
    """下载 → 解压到 .staging → 自检 → 原子 rename。失败一定不留半成品。"""
    home().mkdir(parents=True, exist_ok=True)
    archive = download_asset(tag, asset_name, mirrors, sha, size)
    ver_text = ".".join(str(p) for p in vkey(tag))
    cuda_match = re.search(r"-(cu\d+)\.", asset_name)
    cuda_tag = cuda_match.group(1) if cuda_match else "cu134"
    folder = f"tela-v{ver_text}-{cuda_tag}"
    staging_dir = home() / ".staging" / "unpack"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    try:
        _safe_extract(archive, staging_dir)
        # 有些包多套一层目录，找到含 bin 的那一层
        source = staging_dir
        if not (source / "bin").is_dir():
            nested = [p for p in source.iterdir() if p.is_dir() and (p / "bin").is_dir()]
            if not nested:
                raise RuntimeError("压缩包里找不到 bin/ 目录")
            source = nested[0]

        info = verify_runtime(source)
        target = home() / folder
        if target.exists():
            log(f"目标版本目录已存在，跳过 rename: {target.name}")
        else:
            _move_dir(source, target)
        # verify 是在 .staging 里做的，落位后按正式路径重取一次库位置
        try:
            info["library"] = str(runtime.find_h3_library(target / "bin" / runtime.EXE_NAME))
        except Exception:
            pass
        log(f"安装完成 {folder} (v{info['version']}, ABI {info['abi']})")
        return {"folder": folder, **info}
    except Exception as error:
        # 隔离失败绝不能掩盖真正的错误原因（WinError 5 曾把"包不完整"盖成"拒绝访问"）
        quarantine = home() / ".quarantine"
        try:
            quarantine.mkdir(parents=True, exist_ok=True)
            if staging_dir.exists():
                shutil.move(str(staging_dir), str(quarantine / f"{folder}-{int(time.time())}"))
        except Exception as move_error:
            log(f"隔离失败（忽略，直接删）: {move_error}")
            shutil.rmtree(staging_dir, ignore_errors=True)
        archive.unlink(missing_ok=True)
        raise RuntimeError(f"安装失败: {error}") from error
    finally:
        # 成功时 unpack 可能已被 rename 走，也可能还剩空壳
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        archive.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# 实跑验证标记（v2.274, 2026-12-27）                                           #
# --------------------------------------------------------------------------- #
# 口径：``verify_runtime()`` 只证明「装得上」——可执行文件在、版本串能解析、结构体
# ABI 对得上。它证明不了「跑得通」。所以旧版不能一装上就被清掉：
#   * 最新版**还没有实跑标记**时，prune 保留「最新 + 最近 2 个」；
#   * 最新版**打上实跑标记**后，才按 keep_versions 收到目标数量。
# 标记由 ``engine.py`` 在 generate_latent / refine_latent 真正成功返回后写入，
# 落在 ``tela_runtime/auto_update_verified.json``（与配置/状态同目录，跨机可带）。
VERIFIED_NAME = "auto_update_verified.json"
_VERIFIED_LOCK = threading.Lock()


def verified_path() -> Path:
    return home() / VERIFIED_NAME


def load_verified() -> dict:
    data = read_json(verified_path(), {})
    return data if isinstance(data, dict) else {}


def _version_dir_of(target):
    """接受「版本目录」或「bin 下的可执行文件」，统一解析成版本目录。"""
    try:
        path = Path(target)
    except Exception:
        return None
    if path.is_dir() and path.name.startswith("tela-v"):
        return path
    if not path.is_file():
        return None
    try:
        return runtime.runtime_root(path).parent
    except Exception:
        return None


def mark_verified(target, *, segments=None, note: str = "") -> dict:
    """给「真的跑完过一次出片」的版本打标记（可重复调用，累计 runs）。"""
    version_dir = _version_dir_of(target)
    if version_dir is None:
        raise RuntimeError(f"无法从 {target} 解析版本目录")
    name = version_dir.name
    with _VERIFIED_LOCK:
        marks = load_verified()
        entry = dict(marks.get(name) or {})
        entry.update({
            "version": ".".join(str(p) for p in vkey(name)),
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runs": int(entry.get("runs") or 0) + 1,
        })
        if segments is not None:
            try:
                entry["segments"] = int(segments)
            except (TypeError, ValueError):
                pass
        if note:
            entry["note"] = str(note)[:200]
        marks[name] = entry
        marks["current"] = name
        write_json(verified_path(), marks)
    log(f"实跑通过标记: {name}（第 {entry['runs']} 次）")
    return entry


def is_verified(name: str) -> bool:
    name = str(name)
    marks = load_verified()
    if marks.get(name):
        return True
    return marks.get("current") == name


def prune(keep: int = None) -> list:
    """清理旧版本。

    v2.274 口径：**最新版实跑通过前不删旧版**。
      * 最新版没有实跑标记 → 保留「最新 + 最近 2 个」（至少 3 个，不管 keep_versions 多小）；
      * 最新版已有实跑标记 → 按 ``keep_versions`` 收到目标数量；
      * 当前正在用的版本永远保留，最新版永远保留。
    """
    versions = installed_versions()
    removed = []

    def _cleanup_leftovers():
        for leftover in (home() / ".staging", home() / ".quarantine"):
            if not leftover.is_dir():
                continue
            for entry in leftover.iterdir():
                try:
                    if time.time() - entry.stat().st_mtime > 7 * 86400:
                        shutil.rmtree(entry, ignore_errors=True)
                except OSError:
                    pass

    if not versions:
        _cleanup_leftovers()
        return removed

    if keep is None:
        try:
            keep = int(load_config().get("keep_versions", 2) or 2)
        except (TypeError, ValueError):
            keep = 2
    else:
        keep = int(keep)
    if keep < 1:
        keep = 1

    newest_name = versions[0][1]
    newest_verified = is_verified(newest_name)
    floor = keep if newest_verified else max(keep, 3)
    protected = {newest_name}
    try:
        active = runtime.find_executable()
        protected.add(runtime.runtime_root(active).parent.name)
    except Exception:
        pass

    if not newest_verified and len(versions) > floor:
        log(f"最新版 {newest_name} 尚未实跑通过：旧版只按「最新 + 最近 2 个」保留 {floor} 个")
    for _, name in versions[floor:]:
        if name in protected:
            continue
        path = home() / name
        try:
            shutil.rmtree(path)
            removed.append(name)
            log(f"清理旧版本 {name}（保留 {floor} 个，"
                + ("最新版已实跑通过" if newest_verified else "最新版未实跑") + "）")
        except OSError as error:
            log(f"清理 {name} 失败: {error}")
    _cleanup_leftovers()
    return removed


# --------------------------------------------------------------------------- #
# 一次完整检查                                                                 #
# --------------------------------------------------------------------------- #
def check_once(*, force: bool = False, install_if_newer: bool = True) -> dict:
    config = load_config()
    start = time.time()
    state = load_state()
    # 注意：last_attempt_at 记录本次尝试；checked_at 只在"检查真正完成"时推进。
    # 渲染占用或探测/安装失败时不推进 checked_at，否则一次失败会把下一次检查推到 24h 之后。
    attempt_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = {"last_attempt_at": attempt_at}

    if tela_busy():
        log("检测到 tela 进程正在渲染，本轮推迟（稍后短退避重试）")
        return save_state(last_result="deferred_busy", **result)

    cuda = detect_cuda_tag()
    try:
        latest = fetch_latest(config.get("channel", "stable"))
    except Exception as error:
        log(f"探测失败: {error}")
        failures = list(state.get("failures") or [])[-9:]
        failures.append({"at": attempt_at, "stage": "fetch", "error": str(error)[:200]})
        return save_state(last_result="error", failures=failures, cuda=cuda, **result)

    remote_v = latest["version"]
    local = installed_versions()
    local_v = local[0][0] if local else (0, 0, 0)
    community = fetch_community_hint()
    ahead = fetch_upstream_ahead(latest["tag"])

    asset_name = platform_asset_name(cuda)
    result.update({"latest_remote": latest["tag"], "installed_before": f"{'.'.join(map(str, local_v))}",
                   "cuda": cuda, "community": community, "upstream": ahead})

    if remote_v <= local_v:
        # force 只表示"现在就跑，不等排期"；已是最新时绝不重装同一版本（会白下 462MB）
        log(f"已是最新 (本地 {'.'.join(map(str, local_v))} / 远端 {latest['tag']})")
        return save_state(last_result="up_to_date", checked_at=attempt_at, **result)

    if not config.get("auto_install", True):
        log(f"发现新版本 {latest['tag']}，但 auto_install=false，只记录")
        return save_state(last_result="available", checked_at=attempt_at, **result)

    assets = latest.get("assets") or {}
    asset = assets.get(asset_name) or {}
    sha = asset_sha256(asset, asset_name)
    if not sha:
        sha = fetch_sums(latest["tag"]).get(asset_name, "")
    if not sha:
        log("警告：拿不到官方 SHA-256，仍按镜像下载后做基本校验")
    size = int(asset.get("size") or 0)

    try:
        installed = install(latest["tag"], asset_name, sha, config.get("mirrors"), size)
    except Exception as error:
        log(f"安装失败: {error}")
        failures = list(state.get("failures") or [])[-9:]
        failures.append({"at": attempt_at, "stage": "install", "error": str(error)[:200]})
        return save_state(last_result="error", failures=failures, **result)

    result.update({"installed_after": installed["version"], "folder": installed["folder"],
                   "abi": installed["abi"], "elapsed_seconds": round(time.time() - start, 1)})
    try:
        result["pruned"] = prune()
    except Exception as error:
        log(f"清理旧版本出错（不影响新版本）: {error}")
    return save_state(last_result="installed", checked_at=attempt_at, **result)


def status() -> dict:
    """给 HTTP 端点用的只读快照。"""
    config = load_config()
    state = load_state()
    try:
        info = runtime.runtime_info()
    except Exception as error:
        info = {"ready": False, "error": str(error)}
    return {
        "config": config,
        "state": state,
        "runtime": info,
        "installed": [{"name": name, "version": ".".join(map(str, key))}
                      for key, name in installed_versions()],
        "verified": load_verified(),
        "verified_path": str(verified_path()),
        "busy": tela_busy(),
        "paths": {"home": str(home()), "config": str(config_path()),
                  "state": str(state_path()), "log": str(log_path())},
    }


# --------------------------------------------------------------------------- #
# 后台守护：插件加载即起，按 interval_hours 自己排期                            #
# --------------------------------------------------------------------------- #
class _Daemon(threading.Thread):
    def __init__(self, delay: float, interval_hours: float):
        super().__init__(name="tela-autoupdate", daemon=True)
        self.delay = max(0.0, float(delay))
        self.interval = max(1.0, float(interval_hours)) * 3600.0

    @staticmethod
    def _parse_ts(value):
        if not value:
            return None
        try:
            when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when

    def _due(self) -> bool:
        state = load_state()
        now = datetime.now(timezone.utc)
        last_result = str(state.get("last_result") or "").lower()

        # 渲染占用 / 探测或安装失败：短退避重试，不让一次失败把下一轮推到 24h 后。
        # defer_when_busy_seconds 就是为这个场景准备的（此前是死配置，从未被读取）。
        if last_result in ("deferred_busy", "error"):
            attempt = self._parse_ts(state.get("last_attempt_at"))
            if attempt is None:
                return True
            try:
                base = float(load_config().get("defer_when_busy_seconds", 600) or 600)
            except (TypeError, ValueError):
                base = 600.0
            retry = max(300.0, base) if last_result == "deferred_busy" else max(600.0, base, 1800.0)
            return (now - attempt).total_seconds() >= retry

        # 正常路径：按上次"真正完成的检查"排 24h
        last = self._parse_ts(state.get("checked_at")) or self._parse_ts(state.get("last_attempt_at"))
        if last is None:
            return True
        return (now - last).total_seconds() >= self.interval

    def run(self):
        if self.delay:
            time.sleep(self.delay)
        while True:
            config = load_config()
            interval = max(1.0, float(config.get("interval_hours", 24))) * 3600.0
            try:
                if config.get("enabled", True) and self._due():
                    log("开始每日检查")
                    check_once()
                elif not config.get("enabled", True):
                    pass
            except Exception as error:
                log(f"检查异常: {error}")
            # 每 10 分钟醒一次：既能及时做 busy/失败后的短退避重试，也能让配置变更尽快生效
            time.sleep(min(600.0, max(60.0, interval / 8.0)))


_DAEMON: _Daemon | None = None
_DAEMON_LOCK = threading.Lock()


def start_daemon(delay: float | None = None) -> bool:
    global _DAEMON
    with _DAEMON_LOCK:
        if _DAEMON is not None and _DAEMON.is_alive():
            return False
        config = load_config()
        if not config.get("enabled", True):
            log("自动更新已关闭（auto_update.json enabled=false）")
            return False
        wait = config.get("startup_delay_seconds", 180) if delay is None else delay
        _DAEMON = _Daemon(wait, config.get("interval_hours", 24))
        _DAEMON.start()
        log(f"后台调度已启动：首次检查延迟 {int(wait)}s，周期 {config.get('interval_hours', 24)}h")
        return True
