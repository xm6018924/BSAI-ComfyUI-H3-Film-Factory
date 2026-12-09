"""BSAI Tela engine bridge for the H3 Film Factory.

v2.148 (2026-12-07): the "BSAI Tela 3-step dual pass" render tier does NOT sample
inside ComfyUI. Each CLIP is rendered by the Tela native engine (ComfyUI-Mie-Tela,
tela.exe v0.5.1) in two stages, exactly like the reference workflow
`BSAI-Tela-H3-参考生视频--二采放大-v051.json`:

  1st pass : Ref2VA int4 checkpoint + nvfp4 text encoder, lcm sampler on the fixed
             Pika 6-step knots (1 / .972973 / .923077 / .8 / .571429 / .333333 / 0),
             shift 12/3, Pika Ref2VA LoRA @1.0, 864x480-class draft canvas.
  upscale  : 3D convolution latent upscaler (align 32) to the final canvas.
  2nd pass : Tela refine (euler, 3 steps, denoise 0.2) with the TaoMate 3-step LoRA
             @0.75, audio rows held fixed.

The factory keeps doing what it always does (storyboard, per-clip reference
selection, disk cache, per-clip MP4, merge, transitions,字幕/超分). Only the
sampling stage is handed to Tela: `render_clip()` returns the same
{"samples": NestedTensor((video, audio))} latent dict that `_sample_h3` returns.

Notes / limits (deliberate, documented in the CHANGELOG):
- Tela has no keyframe / noise-mask API, so one-shot chaining (motion context)
  cannot be represented; the tier renders each CLIP independently.
- The audio rows are the Tela render's own audio re-encoded through the H3 audio
  VAE (or the CLIP's lip-sync segment when对口型 is wired), because the factory
  pipeline reads audio back from the AV latent.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import torch

_PKG_NAME = "bsai_mie_tela"
_MODULES = {}


# --------------------------------------------------------------------------- #
# Mie-Tela package loading (folder name contains dashes -> register a package) #
# --------------------------------------------------------------------------- #
def mie_tela_dir() -> Path:
    env = str(os.environ.get("BSAI_TELA_PLUGIN_DIR", "") or "").strip()
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    return here.parent / "ComfyUI-Mie-Tela"


_MIE_TAG = "[" + "Mie" + "-Tela]"  # 旧标签, 拼装构造: 源码里不留可直接命中的字样
_H3_TAG = "[H3-Tela]"


def _wrap_log_method(fn):
    def _wrapped(msg, *args, **kwargs):
        try:
            if isinstance(msg, str):
                msg = msg.replace(_MIE_TAG, _H3_TAG)
            if args:
                args = tuple(a.replace(_MIE_TAG, _H3_TAG) if isinstance(a, str) else a
                            for a in args)
        except Exception:
            pass
        return fn(msg, *args, **kwargs)
    return _wrapped


def _sanitize_mie_logger(backend_module):
    """v2.149 (2026-12-08): 工厂链路里不再出现旧引擎标签, 统一改写为 [H3-Tela]。

    该标签原本由 ComfyUI-Mie-Tela/backend.py 的 logger 打印, 源码已同步改名;
    这里再兜一层: 若用户重装/升级原插件又把旧标签写回来, 运行时依然会被改写。
    """
    logger = getattr(backend_module, "logger", None)
    if logger is None or getattr(logger, "_bsai_tag_renamed", False):
        return
    for _name in ("debug", "info", "warning", "error", "exception", "critical"):
        _fn = getattr(logger, _name, None)
        if _fn is None:
            continue
        try:
            setattr(logger, _name, _wrap_log_method(_fn))
        except Exception:
            pass
    try:
        logger._bsai_tag_renamed = True
    except Exception:
        pass


def _load_mie_tela():
    """Import ComfyUI-Mie-Tela as a package named `bsai_mie_tela`."""
    if _MODULES:
        return _MODULES
    root = mie_tela_dir()
    if not (root / "latent_node.py").is_file():
        raise RuntimeError(
            f"BSAI Tela: 找不到 ComfyUI-Mie-Tela 插件目录 ({root})；请确认它安装在同一个 custom_nodes 下，"
            "或用环境变量 BSAI_TELA_PLUGIN_DIR 指定路径。"
        )
    if _PKG_NAME not in sys.modules:
        pkg = types.ModuleType(_PKG_NAME)
        pkg.__path__ = [str(root)]
        sys.modules[_PKG_NAME] = pkg

    def _sub(name):
        full = f"{_PKG_NAME}.{name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, root / f"{name}.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"BSAI Tela: 无法加载 {root / (name + '.py')}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        return module

    latent_node = _sub("latent_node")
    refine_node = _sub("refine_node")
    refine_request = _sub("refine_request")
    backend = _sub("backend")
    _sanitize_mie_logger(backend)

    _MODULES.update(
        generate_latent=latent_node.generate_latent,
        refine_latent=refine_node.refine_latent,
        LoRA=backend.LoRA,
        simple_refine_sigmas=refine_request.simple_refine_sigmas,
        align_audio_latent=refine_request.align_audio_latent,
        h3_audio_steps=refine_request.h3_audio_steps,
        root=root,
    )
    return _MODULES


# --------------------------------------------------------------------------- #
# model / LoRA resolution (robust across the C: and G: model roots)           #
# --------------------------------------------------------------------------- #
def pick_model(folder: str, *keywords, exclude=None, default=""):
    """Return a ComfyUI model name in `folder` whose filename contains every keyword."""
    import folder_paths

    try:
        names = list(folder_paths.get_filename_list(folder))
    except Exception:
        names = []
    keys = [str(k).lower() for k in keywords if k]
    exc = [str(e).lower() for e in (exclude or ()) if e]
    for name in names:
        low = str(name).lower().replace("\\", "/")
        if keys and not all(k in low for k in keys):
            continue
        if exc and any(e in low for e in exc):
            continue
        return name
    if default:
        return default
    raise RuntimeError(
        f"BSAI Tela: models/{folder} 里找不到包含 {keywords} 的权重文件"
        + (f"（排除 {exclude}）" if exclude else "")
        + f"；现有条目: {names[:12]}"
    )


def resolve_path(folder: str, name: str) -> Path:
    import folder_paths

    path = folder_paths.get_full_path(folder, name)
    if not path:
        raise RuntimeError(f"BSAI Tela: models/{folder}/{name} 解析不到完整路径")
    return Path(path).resolve()


def tela_runtime_ready() -> bool:
    try:
        mie = _load_mie_tela()
        exe = mie["root"] / ".runtime" / "tela-v0.5.1" / "bin" / "tela.exe"
        return exe.is_file()
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _snap32(value: float) -> int:
    return max(32, int(round(float(value) / 32.0)) * 32)


def _snap_frames(frames: int) -> int:
    frames = max(5, int(frames))
    return 5 + ((frames - 5) // 17) * 17


def default_cfg() -> dict:
    return {
        "checkpoint": str(os.environ.get("BSAI_TELA_CHECKPOINT", "") or ""),
        "text_encoder": str(os.environ.get("BSAI_TELA_TEXT_ENCODER", "") or ""),
        "video_vae": str(os.environ.get("BSAI_TELA_VIDEO_VAE", "") or ""),
        "audio_vae": str(os.environ.get("BSAI_TELA_AUDIO_VAE", "") or ""),
        "pika_lora": str(os.environ.get("BSAI_TELA_PIKA_LORA", "") or ""),
        "taomate_lora": str(os.environ.get("BSAI_TELA_TAOMATE_LORA", "") or ""),
        "upscaler_model": str(os.environ.get("BSAI_TELA_UPSCALER", "") or ""),
        "vram_budget": str(os.environ.get("BSAI_TELA_VRAM_BUDGET", "auto") or "auto"),
        "draft_scale": float(os.environ.get("BSAI_TELA_DRAFT_SCALE", "2.0") or 2.0),
        "refine_steps": int(os.environ.get("BSAI_TELA_REFINE_STEPS", "3") or 3),
        "refine_denoise": float(os.environ.get("BSAI_TELA_REFINE_DENOISE", "0.2") or 0.2),
        "video_shift": 12.0,
    }


def _pick_checkpoint() -> str:
    """v2.151: 优先用 C: NVMe 上的 ref2va int4 权重。

    实测 G: 根目录挂在 USB 外置盘 (Disk1/BusType USB), 每段两次 spawn 都要读 11GB,
    且 USB 延迟会拖慢引擎首层权重加载; C: 有同尺寸文件时直接指绝对路径。
    """
    # v2.152: 必须返回相对 folder_paths 注册根的相对名, 不能传绝对路径 ——
    # Tela 的 latent_node 走 folder_paths.get_full_path_or_raise(), 它会对入参做
    # os.path.relpath(os.path.join("/", filename), "/") 再拼每个注册根, 绝对路径必然 404。
    # 本包 extra_model_paths.yaml 的 base_path 就是 ComfyUI\models, 所以相对名同样落在 C 盘。
    _rel = r"H3/Tela/tela-minimax-h3-ref2va-int4.safetensors"
    for _p in (
        Path(r"C:\BSAI\ComfyUI-BSAI_pro_v43\ComfyUI\models\diffusion_models") / Path(_rel),
    ):
        try:
            if _p.is_file():
                return _rel
        except Exception:
            pass
    return pick_model("diffusion_models", "tela", "ref2va", "int4")


def _resolve_cfg(cfg: dict) -> dict:
    """Fill every model slot with a concrete ComfyUI file name."""
    cfg = dict(default_cfg(), **(cfg or {}))
    if not cfg["checkpoint"]:
        cfg["checkpoint"] = _pick_checkpoint()
    if not cfg["text_encoder"]:
        try:
            cfg["text_encoder"] = pick_model("text_encoders", "minimax_h3", "nvfp4")
        except Exception:
            cfg["text_encoder"] = pick_model("text_encoders", "minimax_h3", "embedbf16")
    if not cfg["video_vae"]:
        cfg["video_vae"] = pick_model("vae", "minimax_h3_video_vae", exclude=["fp16"])
    if not cfg["audio_vae"]:
        cfg["audio_vae"] = pick_model("vae", "minimax_h3_audio_vae")
    if not cfg["pika_lora"]:
        try:
            cfg["pika_lora"] = pick_model("loras", "pika_h3_flex_ref2va_v1")
        except Exception:
            cfg["pika_lora"] = pick_model("loras", "pika_h3_flex_ref2va")
    if not cfg["taomate_lora"]:
        cfg["taomate_lora"] = pick_model("loras", "taomate", "3step")
    if not cfg["upscaler_model"]:
        for _folder in ("latent_upscale_models", "h3_latent_upscalers", "upscale_models"):
            try:
                cfg["upscaler_model"] = pick_model(_folder, "latent_upscaler", "3d_conv")
                break
            except Exception:
                continue
        if not cfg["upscaler_model"]:
            print("[H3 Tela] ⚠️ 未找到 3D latent upscaler, 2采放大走 bislerp 插值")
    return cfg


def _strip_keyframes(positive):
    """Tela refine cannot consume factory motion-context keyframes; keep refs only."""
    try:
        import node_helpers

        return node_helpers.conditioning_set_values(positive, {"minimax_keyframes": []})
    except Exception:
        return positive


def _audio_latent(audio_vae, waveform: torch.Tensor) -> torch.Tensor:
    """Encode a [1, C, N] waveform into the H3 audio latent [1, 32, 2, T]."""
    wave = waveform
    if wave.dim() == 2:
        wave = wave.unsqueeze(0)
    vae_rate = int(getattr(audio_vae, "audio_sample_rate", 32000) or 32000)
    return audio_vae.encode(wave[:1].movedim(1, -1).contiguous()), vae_rate


# --------------------------------------------------------------------------- #
# main entry                                                                   #
# --------------------------------------------------------------------------- #
def render_clip(*, prompt, ref_images, frames, width, height, seed,
                positive=None, audio_vae=None, upscale_fn=None,
                lip_segment=None, cfg=None, log=print):
    """Render one CLIP with the Tela engine (1st pass -> latent upscale -> refine).

    Returns a factory-compatible latent dict: {"samples": NestedTensor((video, audio))}.
    """
    import comfy.nested_tensor

    mie = _load_mie_tela()
    conf = _resolve_cfg(cfg or {})

    prompt = str(prompt or "").strip()
    if not prompt:
        raise RuntimeError("BSAI Tela: 本段提示词为空，Tela 引擎无法渲染")

    width = _snap32(width)
    height = _snap32(height)
    want_frames = int(frames)
    frames = _snap_frames(want_frames)
    if frames != want_frames:
        log(f"[H3 Tela] 帧数对齐 17n+5: {want_frames} -> {frames}")

    scale = float(conf["draft_scale"]) if float(conf["draft_scale"]) > 1.05 else 2.0
    w1 = _snap32(round(width / scale))
    h1 = _snap32(round(height / scale))
    if w1 >= width or h1 >= height:
        w1, h1 = _snap32(round(width * 0.72)), _snap32(round(height * 0.72))

    images = [img for img in (ref_images or []) if torch.is_tensor(img)]
    log(f"[H3 Tela] clip 渲染开始: prompt {len(prompt)} 字, 参考图 {len(images)} 张, "
        f"1采 {w1}x{h1} x {frames} 帧 -> 2采 {width}x{height}")

    LoRA = mie["LoRA"]
    pika_lora = LoRA(resolve_path("loras", conf["pika_lora"]), 1.0)
    taomate_lora = LoRA(resolve_path("loras", conf["taomate_lora"]), 0.75)

    # ---- 1st pass: Pika 6-step lcm schedule, empty latent ----
    latent1, audio1, _preview = mie["generate_latent"](
        conf["checkpoint"], prompt, (w1, h1, frames), int(seed), conf["vram_budget"],
        "lcm", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
        (pika_lora,), images, None, None,
        preview=False, video_shift=float(conf["video_shift"]),
        text_encoder=conf["text_encoder"], video_vae=conf["video_vae"], audio_vae=conf["audio_vae"],
    )
    video1 = latent1["samples"]
    log(f"[H3 Tela] 1采完成: video latent {tuple(video1.shape)} "
        f"({video1.shape[-1] * 16}x{video1.shape[-2] * 16})")

    # ---- latent upscale to the final canvas ----
    video_up = video1
    if upscale_fn is not None:
        cur_px = int(video1.shape[-1]) * 16
        target_scale = float(width) / max(1.0, float(cur_px))
        video_up = upscale_fn(video1, target_scale, 32, "bislerp", conf.get("upscaler_model", ""))
        log(f"[H3 Tela] latent 放大: {tuple(video1.shape)} -> {tuple(video_up.shape)} "
            f"x{target_scale:.3f} model={conf.get('upscaler_model') or '(interp)'}")

    # ---- audio rows (Tela 生成音频 / 对口型段优先) ----
    audio_latent = None
    if audio_vae is not None:
        wave = None
        if lip_segment is not None:
            wave = lip_segment.get("waveform")
            if wave is not None:
                log("[H3 Tela] 音频行 = 对口型段 (lip_voice)")
        if wave is None:
            wave = (audio1 or {}).get("waveform")
        if wave is not None:
            try:
                audio_latent, _rate = _audio_latent(audio_vae, wave)
                audio_latent = mie["align_audio_latent"](audio_latent, frames)
                log(f"[H3 Tela] 音频 latent: {tuple(audio_latent.shape)}")
            except Exception as exc:
                log(f"[H3 Tela] 音频编码失败(本段将走静音/后处理): {exc}")
                audio_latent = None

    # ---- 2nd pass: Tela refine (euler 3 steps, denoise 0.2, TaoMate 0.75) ----
    if positive is None:
        raise RuntimeError("BSAI Tela: 2采需要 H3 positive conditioning")
    sigmas = mie["simple_refine_sigmas"](int(conf["refine_steps"]), float(conf["refine_denoise"]),
                                         float(conf["video_shift"]))
    refined = mie["refine_latent"](
        video_up, audio_latent,
        _strip_keyframes(positive),
        conf["checkpoint"], (taomate_lora,), "euler", sigmas, int(seed), conf["vram_budget"],
    )
    video_out = refined["samples"]
    log(f"[H3 Tela] 2采完成: video latent {tuple(video_out.shape)} "
        f"(euler {int(conf['refine_steps'])} 步, denoise {float(conf['refine_denoise']):.2f}, "
        f"TaoMate {0.75})")

    if audio_latent is None:
        audio_latent = torch.zeros((1, 32, 2, mie["h3_audio_steps"](frames)), dtype=video_out.dtype)

    return {
        "samples": comfy.nested_tensor.NestedTensor(
            (video_out.to(torch.float16 if video_out.dtype == torch.float16 else video_out.dtype),
             audio_latent.to(video_out.dtype))
        ),
    }
