"""
BSAI Asset Library Server
API endpoints for file upload, thumbnail generation, and asset management.
Files are stored in input/bsai_assets/{images,videos,audio}/.
"""

import os
import io
import base64
import json

try:
    from server import PromptServer
    from aiohttp import web
    _HAS_SERVER = True
except Exception:
    _HAS_SERVER = False

try:
    import folder_paths
    _HAS_FOLDER_PATHS = True
except Exception:
    _HAS_FOLDER_PATHS = False

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

_IMG_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
_VID_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv')
_AUD_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a')
# Security: only these asset types may be addressed by name from HTTP handlers.
_ASSET_TYPE_WHITELIST = ('images', 'videos', 'audios', 'audio')
_ASSET_EXTS = _IMG_EXTS + _VID_EXTS + _AUD_EXTS


def _asset_ext_allowed(filename):
    """Only media extensions may be stored or served from the asset routes."""
    return os.path.splitext(str(filename or ''))[1].lower() in _ASSET_EXTS


def _unsafe_path_text(value):
    """True when a caller-supplied path string must be refused before I/O.

    On Windows, resolving a network-share (UNC) value makes the machine
    connect to that host and authenticate with the signed-in account, so
    such values are rejected as text before any realpath/isdir call.
    """
    text = str(value or '').strip()
    if text[0:2] in ('\\\\', '//') or '://' in text:
        return True
    return '..' in [p for p in text.replace('\\', '/').split('/')]


def _get_asset_base():
    if _HAS_FOLDER_PATHS:
        return os.path.realpath(folder_paths.get_input_directory())
    return os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..', 'input'))


def _get_asset_dir(asset_type):
    # Confine asset_type to the whitelist; a caller-supplied path (e.g. "../../..")
    # must never be able to redirect writes outside the asset base.
    if asset_type not in _ASSET_TYPE_WHITELIST:
        asset_type = 'images'
    base = _get_asset_base()
    d = os.path.join(base, 'bsai_assets', asset_type)
    os.makedirs(d, exist_ok=True)
    return os.path.realpath(d)


def _get_asset_root():
    """Base asset directory (bsai_assets/) without a type subdir — used for the manifest."""
    root = os.path.join(_get_asset_base(), 'bsai_assets')
    os.makedirs(root, exist_ok=True)
    return os.path.realpath(root)


def _confine_path(base_dir, name):
    """Join `name` under base_dir and reject absolute paths / '..' escapes.

    Returns the real, confined absolute path, or None when the candidate
    would escape base_dir.
    """
    if not name:
        return None
    base_real = os.path.realpath(base_dir)
    cand = os.path.realpath(os.path.join(base_real, os.path.basename(str(name))))
    if os.path.commonpath([base_real, cand]) != base_real:
        return None
    return cand


def _make_thumbnail(path, size=80):
    if not _HAS_PIL:
        return None
    try:
        if path.lower().endswith(_IMG_EXTS):
            img = Image.open(path).convert('RGB')
        elif _HAS_CV2 and path.lower().endswith(_VID_EXTS):
            cap = cv2.VideoCapture(path)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return None
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
        else:
            return None
        img.thumbnail((size, size), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=50)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    except Exception:
        return None


if _HAS_SERVER:
    @PromptServer.instance.routes.post("/bsai/upload_asset")
    async def upload_asset(request):
        asset_type = request.query.get('type', 'images')
        target_dir = _get_asset_dir(asset_type)
        if _confine_path(target_dir, asset_type) is None:
            return web.json_response({"error": "Invalid asset type"}, status=400)

        reader = await request.multipart()
        async for field in reader:
            if field.name == 'file':
                filename = os.path.basename(field.filename or 'unnamed')
                if not _asset_ext_allowed(filename):
                    return web.json_response(
                        {"error": "Unsupported file type: upload image, video or audio only"},
                        status=400)

                base, ext = os.path.splitext(filename)
                counter = 1
                filepath = os.path.join(target_dir, filename)
                while os.path.exists(filepath):
                    filename = f"{base}_{counter}{ext}"
                    filepath = os.path.join(target_dir, filename)
                    counter += 1

                with open(filepath, 'wb') as f:
                    while True:
                        chunk = await field.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)

                print(f"[BSAI AssetServer] Uploaded: {filename} -> {asset_type}/")
                return web.json_response({
                    "filename": filename,
                })

        return web.json_response({"error": "No file field found"}, status=400)

    @PromptServer.instance.routes.get("/bsai/asset_file")
    async def serve_asset_file(request):
        """Serve raw asset files directly — browser does thumbnailing via CSS, no PIL needed."""
        asset_type = request.query.get('type', 'images')
        filename = os.path.basename(request.query.get('filename', ''))
        if not filename:
            return web.json_response({"error": "Missing filename"}, status=400)
        target_dir = _get_asset_dir(asset_type)
        filepath = _confine_path(target_dir, filename)
        if not filepath or not os.path.exists(filepath):
            return web.json_response({"error": "File not found"}, status=404)
        if not _asset_ext_allowed(filename):
            # An uploaded HTML or SVG file would otherwise open as a page on
            # the ComfyUI origin; only media extensions are served here.
            return web.json_response({"error": "File type not served"}, status=404)
        return web.FileResponse(
            filepath,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @PromptServer.instance.routes.get("/bsai/video_frame")
    async def serve_video_frame(request):
        """Extract first frame from a video and serve as JPEG — for thumbnail display."""
        filename = os.path.basename(request.query.get('filename', ''))
        if not filename:
            return web.json_response({"error": "Missing filename"}, status=400)
        target_dir = _get_asset_dir('videos')
        filepath = _confine_path(target_dir, filename)
        if not filepath or not os.path.exists(filepath):
            return web.json_response({"error": "File not found"}, status=404)
        if _HAS_CV2:
            try:
                cap = cv2.VideoCapture(filepath)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    return web.Response(body=buf.tobytes(), content_type='image/jpeg')
            except Exception as e:
                print(f"[BSAI AssetServer] Video frame extraction failed: {e}")
        return web.json_response({"error": "Failed to extract frame"}, status=500)

    @PromptServer.instance.routes.post("/bsai/replace_asset")
    async def replace_asset(request):
        asset_type = request.query.get('type', 'images')
        old_filename = request.query.get('old_filename', '')
        target_dir = _get_asset_dir(asset_type)

        # Delete old file
        if old_filename:
            old_path = os.path.join(target_dir, os.path.basename(old_filename))
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except Exception as e:
                    print(f"[BSAI AssetServer] Failed to delete old file: {e}")

        reader = await request.multipart()
        async for field in reader:
            if field.name == 'file':
                filename = os.path.basename(field.filename or 'unnamed')
                if not _asset_ext_allowed(filename):
                    return web.json_response(
                        {"error": "Unsupported file type: upload image, video or audio only"},
                        status=400)

                base, ext = os.path.splitext(filename)
                counter = 1
                filepath = os.path.join(target_dir, filename)
                while os.path.exists(filepath):
                    filename = f"{base}_{counter}{ext}"
                    filepath = os.path.join(target_dir, filename)
                    counter += 1

                with open(filepath, 'wb') as f:
                    while True:
                        chunk = await field.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)

                print(f"[BSAI AssetServer] Replaced: {old_filename} -> {filename} in {asset_type}/")
                return web.json_response({
                    "filename": filename,
                })

        return web.json_response({"error": "No file field found"}, status=400)

    @PromptServer.instance.routes.get("/bsai/asset_thumbnail")
    async def get_asset_thumbnail(request):
        filename = request.query.get('filename', '')
        asset_type = request.query.get('type', 'images')
        if not filename:
            return web.json_response({"error": "Missing filename"}, status=400)

        target_dir = _get_asset_dir(asset_type)
        filepath = _confine_path(target_dir, filename)
        if not filepath:
            return web.json_response({"error": "File not found", "thumbnail": None}, status=404)

        if not os.path.exists(filepath):
            return web.json_response({"error": "File not found", "thumbnail": None}, status=404)

        thumb = _make_thumbnail(filepath)
        return web.json_response({"thumbnail": thumb})

    @PromptServer.instance.routes.get("/bsai/list_all_assets")
    async def list_all_assets(request):
        """Return all assets from default bsai_assets directories with thumbnails.
        Uses asset_order.json manifest for correct ordering (matches Asset Library UI)."""
        manifest_path = os.path.join(_get_asset_root(), "asset_order.json")
        manifest = {}
        try:
            if os.path.isfile(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
        except Exception:
            manifest = {}

        result = {"images": [], "videos": [], "audios": []}
        for asset_type, exts, key in [
            ("images", _IMG_EXTS, "images"),
            ("videos", _VID_EXTS, "videos"),
            ("audios", _AUD_EXTS, "audios"),
        ]:
            d = _get_asset_dir(asset_type)
            if not os.path.isdir(d):
                continue
            all_files = [f for f in os.listdir(d) if f.lower().endswith(exts)]

            # The manifest is the single source of truth for what the user
            # has chosen. When "Remove All" clears an entry to [] we MUST
            # honour that and return an empty list — scanning the directory
            # as a fallback resurrects deleted assets. Only when the manifest
            # has no such key at all (first run) do we scan the directory.
            ordered = manifest.get(key, None)
            if ordered is not None:
                files = [f for f in ordered if f in all_files]
            else:
                files = list(all_files)

            for i, fname in enumerate(files):
                entry = {"index": i + 1, "name": fname}
                result[key].append(entry)
        return web.json_response(result)

    @PromptServer.instance.routes.post("/bsai/save_asset_order")
    async def save_asset_order(request):
        """Save the current asset order from Asset Library widget values."""
        try:
            post = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        manifest_path = os.path.join(_get_asset_root(), "asset_order.json")
        try:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(post, f, ensure_ascii=False, indent=2)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"ok": True})

    @PromptServer.instance.routes.post("/bsai/remove_all_assets")
    async def remove_all_assets(request):
        """Delete all files of a given asset type from disk.
        Returns per-file failures and also clears the matching entry in
        asset_order.json, so a stale manifest cannot bring them back."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        asset_type = str(body.get("asset_type", ""))
        # Canonical directory name is "audios"; accept legacy "audio".
        dir_type = "audios" if asset_type == "audio" else asset_type
        manifest_key = "audios" if dir_type == "audio" else dir_type
        if manifest_key not in ("images", "videos", "audios"):
            return web.json_response({"error": "Invalid asset_type"}, status=400)
        d = _get_asset_dir(dir_type)
        deleted = 0
        failed = []
        for fname in os.listdir(d):
            filepath = os.path.join(d, fname)
            try:
                if os.path.isfile(filepath):
                    os.remove(filepath)
                    deleted += 1
            except OSError as e:
                failed.append({"name": fname, "error": str(e)})

        manifest_path = os.path.join(_get_asset_root(), "asset_order.json")
        try:
            manifest = {}
            if os.path.isfile(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            manifest[manifest_key] = []
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[BSAI AssetServer] Failed to clear manifest entry: {e}")

        return web.json_response({
            "ok": len(failed) == 0,
            "deleted": deleted,
            "failed": failed,
        })

    @PromptServer.instance.routes.post("/bsai/remove_asset")
    async def remove_asset(request):
        """Delete a single asset file from disk and prune it from the manifest.
        Backs the per-thumbnail X button: previously the X only removed the
        DOM element, so the file stayed on disk and 'resurrected' on reload."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        asset_type = str(body.get("asset_type", ""))
        filename = str(body.get("filename", "")).strip()
        # Canonical directory name is "audios"; accept legacy "audio".
        dir_type = "audios" if asset_type == "audio" else asset_type
        manifest_key = "audios" if dir_type == "audio" else dir_type
        if manifest_key not in ("images", "videos", "audios"):
            return web.json_response({"error": "Invalid asset_type"}, status=400)
        if not filename:
            return web.json_response({"error": "Missing filename"}, status=400)
        d = _get_asset_dir(dir_type)
        filepath = _confine_path(d, filename)
        if not filepath:
            return web.json_response({"error": "Invalid filename"}, status=400)
        err = None
        existed = False
        if os.path.isfile(filepath):
            existed = True
            try:
                os.remove(filepath)
            except OSError as e:
                err = str(e)
        # Authoritatively drop the name from the manifest entry (idempotent).
        manifest_path = os.path.join(_get_asset_root(), "asset_order.json")
        try:
            manifest = {}
            if os.path.isfile(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            lst = manifest.get(manifest_key)
            if isinstance(lst, list) and filename in lst:
                manifest[manifest_key] = [x for x in lst if x != filename]
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[BSAI AssetServer] Failed to prune manifest entry: {e}")
        if err:
            return web.json_response({"ok": False, "deleted": False, "error": err}, status=500)
        return web.json_response({"ok": True, "deleted": filename, "existed": existed})

    @PromptServer.instance.routes.get("/bsai/list_fonts")
    async def list_fonts(request):
        """List system fonts from Windows Fonts folder."""
        fonts_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        fonts = []
        if os.path.isdir(fonts_dir):
            for f in os.listdir(fonts_dir):
                if f.lower().endswith(('.ttf', '.otf', '.ttc')):
                    fonts.append(f)
        return web.json_response({"fonts": sorted(fonts)})

    @PromptServer.instance.routes.post("/bsai/scan_assets")
    async def scan_assets(request):
        """Legacy endpoint for directory-based scanning (backward compatibility)."""
        try:
            post = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        image_dir = post.get("image_directory", "")
        video_dir = post.get("video_directory", "")
        audio_dir = post.get("audio_directory", "")

        def resolve(path):
            if not path:
                return None
            p = path.strip().strip('"').strip("'")
            if _unsafe_path_text(p):
                return None
            if _HAS_FOLDER_PATHS:
                # Security: only allow paths inside the ComfyUI input/output dirs.
                allowed_bases = [os.path.realpath(folder_paths.get_input_directory()),
                                 os.path.realpath(folder_paths.get_output_directory())]
                if os.path.isabs(p):
                    bases_text = [os.path.normcase(os.path.normpath(b)) for b in allowed_bases]
                    p_text = os.path.normcase(os.path.normpath(p))
                    if not any(p_text == b or p_text.startswith(b + os.sep) for b in bases_text):
                        return None
                    real = os.path.realpath(p)
                    if any(os.path.commonpath([b, real]) == b for b in allowed_bases) and os.path.isdir(real):
                        return real
                    return None
                for base_func in [folder_paths.get_input_directory, folder_paths.get_output_directory]:
                    full = os.path.realpath(os.path.join(os.path.realpath(base_func()), p))
                    if os.path.isdir(full) and any(os.path.commonpath([b, full]) == b for b in allowed_bases):
                        return full
                return None
            if os.path.isabs(p) and os.path.isdir(p):
                return p
            return p if os.path.isdir(p) else None

        result = {"images": [], "videos": [], "audios": []}
        for dirpath, exts, key in [
            (resolve(image_dir), _IMG_EXTS, "images"),
            (resolve(video_dir), _VID_EXTS, "videos"),
            (resolve(audio_dir), _AUD_EXTS, "audios"),
        ]:
            if dirpath and os.path.isdir(dirpath):
                files = sorted(
                    [f for f in os.listdir(dirpath) if f.lower().endswith(exts)],
                    key=lambda s: s.lower()
                )
                for i, fname in enumerate(files):
                    fpath = os.path.join(dirpath, fname)
                    entry = {"index": i + 1, "name": fname, "thumbnail": _make_thumbnail(fpath)}
                    result[key].append(entry)

        return web.json_response(result)


# ===================================================================== #
# Tela 运行时自动更新（v2.216）
# 全部逻辑在 tela_native/updater.py，这里只暴露只读状态 + 手动触发/改配置。
# ===================================================================== #
@PromptServer.instance.routes.get("/bsai/tela/update_status")
async def tela_update_status(request):
    try:
        from .tela_native import updater
        return web.json_response(updater.status())
    except Exception as error:
        return web.json_response({"error": str(error)}, status=500)


@PromptServer.instance.routes.post("/bsai/tela/update_now")
async def tela_update_now(request):
    """立即跑一次检查。检查会下载 ~460MB，必须放到线程里，不能阻塞事件循环。"""
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    force = bool(payload.get("force", True))
    try:
        from .tela_native import updater
    except Exception as error:
        return web.json_response({"error": str(error)}, status=500)

    import threading as _threading

    def _worker():
        try:
            updater.check_once(force=force)
        except Exception as error:  # 后台线程不能让异常逃逸
            updater.log(f"手动检查异常: {error}")

    _threading.Thread(target=_worker, name="tela-update-manual", daemon=True).start()
    return web.json_response({"started": True, "force": force})


@PromptServer.instance.routes.post("/bsai/tela/update_config")
async def tela_update_config(request):
    """改配置：enabled / interval_hours / keep_versions / channel / auto_install。"""
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)
    if not isinstance(payload, dict):
        return web.json_response({"error": "expect object"}, status=400)
    try:
        from .tela_native import updater
    except Exception as error:
        return web.json_response({"error": str(error)}, status=500)

    allowed = {"enabled", "interval_hours", "keep_versions", "channel", "auto_install",
               "startup_delay_seconds", "defer_when_busy_seconds"}
    config = updater.load_config()
    changed = {}
    for key, value in payload.items():
        if key not in allowed:
            continue
        if key == "channel" and value not in ("stable", "any"):
            return web.json_response({"error": "channel must be stable|any"}, status=400)
        if key == "interval_hours":
            value = max(1.0, float(value))
        if key == "keep_versions":
            value = max(1, int(value))
        if key in ("enabled", "auto_install"):
            value = bool(value)
        config[key] = value
        changed[key] = value
    updater.write_json(updater.config_path(), config)
    return web.json_response({"ok": True, "changed": changed, "config": config})
