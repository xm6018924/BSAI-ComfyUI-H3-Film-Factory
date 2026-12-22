"""BSAI Tela engine bridge for the H3 Film Factory.

v2.156 (2026-12-10): 所有路径相对化 —— 运行时由 `<安装根>\tela_runtime` 推导，int4
权重只返回相对 folder_paths 的相对名，写死盘符/版本目录的逻辑全部删除。

v2.155 (2026-12-10): the engine is now vendored as `tela_native/` inside this
plugin. The factory no longer imports anything from the ComfyUI-Mie-Tela
plugin directory, and the runtime is resolved from `<install root>\tela_runtime`
(or BSAI_TELA_RUNTIME / TELA_EXECUTABLE), so the plugin can be deleted.

v2.148 (2026-12-07): the "BSAI Tela 3-step dual pass" render tier does NOT sample
inside ComfyUI. Each CLIP is rendered by the Tela native engine (tela.exe
v0.5.18-cu134, H3 ABI 5) in two stages, exactly like the reference workflow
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

_PKG_NAME = "bsai_tela_native"
_MODULES = {}


# --------------------------------------------------------------------------- #
# vendored engine loading (自包含, 不再依赖 ComfyUI-Mie-Tela 插件目录)          #
# --------------------------------------------------------------------------- #
def vendor_dir() -> Path:
    return Path(__file__).resolve().parent / "tela_native"


def _load_native():
    """Import the vendored `tela_native` package that ships with this plugin."""
    if _MODULES:
        return _MODULES
    root = vendor_dir()
    if not (root / "engine.py").is_file():
        raise RuntimeError(f"BSAI Tela: 缺少内嵌引擎目录 {root}（tela_native/engine.py）")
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

    engine = _sub("engine")
    refine_request = _sub("refine_request")
    runtime = _sub("runtime")

    _MODULES.update(
        generate_latent=engine.generate_latent,
        refine_latent=engine.refine_latent,
        LoRA=engine.LoRA,
        simple_refine_sigmas=refine_request.simple_refine_sigmas,
        align_audio_latent=refine_request.align_audio_latent,
        h3_audio_steps=refine_request.h3_audio_steps,
        runtime=runtime,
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
        info = _load_native()["runtime"].runtime_info()
        return bool(info.get("ready"))
    except Exception:
        return False


def tela_runtime_info() -> dict:
    try:
        return _load_native()["runtime"].runtime_info()
    except Exception as error:
        return {"ready": False, "error": str(error)}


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
        # v2.180 (2026-12-11): Tela 0.5.19 能力位。默认值与 0.5.18 的既有配方一致，
        # 不改变「Tela 三步双采」档的成片行为；要试验新能力才动这些键。
        #   sampler_1st / sampler_2nd : 一采/二采积分器，res_2s 为 0.5.19 新增
        #   swiglu_quant              : on/off/""（""=引擎默认）
        #   plato_key                 : Plato Keys 投影权重路径（需要额外文件）
        #   upscaler                  : RelayVSR/SeedVR2 规格串（像素侧，见文档）
        #   canvas / canvas_mask / canvas_denoise : 局部重绘输入（H3 latent/图像/视频）
        "sampler_1st": str(os.environ.get("BSAI_TELA_SAMPLER_1ST", "lcm") or "lcm"),
        "sampler_2nd": str(os.environ.get("BSAI_TELA_SAMPLER_2ND", "euler") or "euler"),
        # v2.182: 一采 knots 可覆盖（等耗时画质档：res_2s + 4 knots）。留空 = Pika 官方 6 步曲线。
        "first_knots": str(os.environ.get("BSAI_TELA_FIRST_KNOTS", "") or ""),
        "swiglu_quant": str(os.environ.get("BSAI_TELA_SWIGLU_QUANT", "") or ""),
        "plato_key": str(os.environ.get("BSAI_TELA_PLATO_KEY", "") or ""),
        "upscaler": str(os.environ.get("BSAI_TELA_UPSCALER", "") or ""),
        # v2.231: H3 二采显存调度 —— refiner 常驻 host RAM(约 1.5 GiB 系统内存)，
        # 给 DiT 权重让出显存常驻块。auto=引擎自决，host=强制放系统内存。
        "refiner_residency": "host",
        # v2.231: 二采显存预算。工厂进程内跑时 ComfyUI 自身还占 ~6 GiB，
        # 引擎按 auto 读到的空闲值偏大 -> 权重被挤成流式(resident 24/50、
        # cuda_graph 关、DiT 855 s/294 帧)。实测同样 1.99MP 下 16gb+host 是
        # resident 50/50、峰值 15.6 GiB、DiT 254 s/147 帧(折算 294 帧约 509 s)。
        # 空字符串 = 沿用 vram_budget（auto）。
        "refine_vram_budget": "16gb",
        "canvas": str(os.environ.get("BSAI_TELA_CANVAS", "") or ""),
        "canvas_mask": str(os.environ.get("BSAI_TELA_CANVAS_MASK", "") or ""),
        "canvas_denoise": float(os.environ.get("BSAI_TELA_CANVAS_DENOISE", "0") or 0),
        # v2.215 (2026-12-22): Tela 0.5.23+ Spectral Tracing 提速（off|on|speed|on:<delta>）。
        # 默认 "" = 不下发 = 与 0.5.24 逐位一致（已实测 0.5.24 vs 0.5.26 同参数 PSNR=inf/SSIM=1.000）。
        # 这台 5090 Laptop(sm_120) 24G 上实测：spectral on 让 DiT 15.45s->11.33s（1.36x），
        # 但 SSIM 只有 0.57/PSNR 16.4dB，属有损近似；要快就显式开，默认保画质。
        "spectral": "",
        # v2.222 (2026-12-22): 稀疏注意力细调 + 资源预算（对齐官方 recipe 与 Mie-Tela 的参数编排）
        #   spark_topk / spark_warmup   : 稀疏块采样比例/预热比例。官方 recipe 用 0.15/0.12 提速；
        #                                 "" = 引擎默认（0.2/0.2），与 v2.221 逐位一致。
        #   spark_reblock_reuse         : 块排序跨窗复用。官方口径：steps<=4 应设 off
        #                                 （多 +1% DiT 时间，换跨窗主体连续性不被稀疏排序带偏）。
        #                                 "" = 自动：二采步数<=4 时下发 off，其余不下发。
        #   ram_budget                  : host RAM 上限（如 56gb）。"" = 引擎默认=物理内存。
        #                                 63.5G 机器被撑满会走 heap_host_pageable 换页，反而变慢。
        #   spill_dir                   : 磁盘溢写目录。引擎默认落 ~/.cache/tela/spill（C 盘）。
        #                                 给个 D/G 盘路径可避免系统盘写满，NVMe 直读也更快。
        #   preload_codecs              : on/off。CLI 默认 off、serve 默认 on；二采显式 on 省编解码预载。
        "spark_topk": str(os.environ.get("BSAI_TELA_SPARK_TOPK", "") or ""),
        "spark_warmup": str(os.environ.get("BSAI_TELA_SPARK_WARMUP", "") or ""),
        "spark_reblock_reuse": str(os.environ.get("BSAI_TELA_SPARK_REBLOCK_REUSE", "") or ""),
        "ram_budget": str(os.environ.get("BSAI_TELA_RAM_BUDGET", "") or ""),
        "spill_dir": str(os.environ.get("BSAI_TELA_SPILL_DIR", "") or ""),
        "preload_codecs": str(os.environ.get("BSAI_TELA_PRELOAD_CODECS", "") or ""),
    }


def _pick_checkpoint() -> str:
    """选 ref2va int4 权重, 全部走 folder_paths 相对名 (不写死任何盘符/安装路径)。

    v2.156: 原 v2.151 用 `C:\\BSAI\\ComfyUI-BSAI_pro_v43\\...` 绝对路径判断文件存在,
    升级到 v45 或换盘符就直接失效, 已删除。现在只返回相对 folder_paths 注册根的
    相对名, 由 extra_model_paths.yaml 的 base_path 决定实际落盘位置; 想强制指定某个
    副本用环境变量 BSAI_TELA_CHECKPOINT=H3/Tela/xxx.safetensors。

    注: 这里必须返回相对名而不是绝对路径 —— latent_worker / media.checkpoint_path 都走
    folder_paths.get_full_path_or_raise(), 它会 os.path.relpath(os.path.join("/", filename), "/")
    再拼每个注册根, 绝对路径必然 404。
    """
    _rel = "H3/Tela/tela-minimax-h3-ref2va-int4.safetensors"
    try:
        import folder_paths

        _full = folder_paths.get_full_path("diffusion_models", _rel)
        if _full:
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

    native = _load_native()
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

    LoRA = native["LoRA"]
    pika_lora = LoRA(resolve_path("loras", conf["pika_lora"]), 1.0)
    # v2.179: TaoMate 强度可配（默认 0.75）。口型优先时工厂传 0.45 —— 这颗 3 步
    # LoRA 会重造五官细节，压得太狠会把一采已经对上音频的嘴型抹掉。
    _taomate_w = float(conf.get("taomate_strength", 0.75) or 0.75)
    taomate_lora = LoRA(resolve_path("loras", conf["taomate_lora"]), _taomate_w)

    # ---- v2.161 (2026-12-11): 一采必须拿 lip_voice 当「强制音频」 ----
    # 旧实现一采 reference_audio=None 且 audio_mode 缺省 "generate": 引擎按
    # --audio generate 自造一条对白音轨, 视频口型跟着那条自造音轨动; 工厂随后
    # 只把音频行换成 lip_voice(tela_engine 里的 audio_latent), 于是成片"声音对、
    # 口型全错"。H3 的口型由 AV latent 的音频行驱动, 一采不喂 lip_voice 就没有
    # 任何环节能把它锁回来 —— 二采 denoise 0.2 只能在既成口型上微调。
    # 修法: 把本段 lip_segment(已含段头 context 重叠、与 frames 严格同长)作为
    # reference_audio 传进去 + audio_mode="forced", 引擎按 --audio forced 在
    # 该音轨条件下生成, 口型与 lip_voice 同源; 二采再用同一段音频 refine。
    # 回滚开关: BSAI_TELA_FORCE_LIP_AUDIO=0 → 恢复旧 generate 行为。
    _force_lip = str(os.environ.get("BSAI_TELA_FORCE_LIP_AUDIO", "1")).strip().lower() \
        not in ("0", "false", "off", "no", "")
    lip_audio = None
    if _force_lip and lip_segment is not None:
        _lip_wave = lip_segment.get("waveform")
        if torch.is_tensor(_lip_wave) and _lip_wave.numel() > 0 and int(_lip_wave.shape[-1]) > 0:
            _sr = int(lip_segment.get("sample_rate") or 32000)
            # 强制音频必须与本段帧数严格同长(引擎按 frames/24s 取音轨):
            # 段长差几个样本时宁可补静音/截尾, 也不让引擎自己判长度。
            _need = max(1, int(round(float(frames) / 24.0 * float(_sr))))
            _have = int(_lip_wave.shape[-1])
            if _have != _need:
                if _have > _need:
                    _lip_wave = _lip_wave[..., :_need]
                else:
                    _pad = torch.zeros(*_lip_wave.shape[:-1], _need - _have,
                                       dtype=_lip_wave.dtype, device=_lip_wave.device)
                    _lip_wave = torch.cat([_lip_wave, _pad], dim=-1)
                log(f"[H3 Tela] 强制音频长度对齐帧数: {_have} -> {_need} samples "
                    f"({frames} 帧 @ {_sr}Hz)")
            lip_audio = {"waveform": _lip_wave, "sample_rate": _sr}
    audio_mode = "forced" if lip_audio is not None else "generate"
    if lip_audio is not None:
        _lip_dur = int(lip_audio["waveform"].shape[-1]) / float(lip_audio["sample_rate"])
        log(f"[H3 Tela] 1采强制音频 = lip_voice ({_lip_dur:.2f}s @ {audio_mode}, "
            f"覆盖 {frames} 帧 ≈ {frames / 24.0:.2f}s)")
    elif lip_segment is not None:
        log("[H3 Tela] 一采未拿到可用的 lip_voice 波形 → 退回 audio_mode=generate, "
            "本段口型不会与输入音频同步")

    # ---- v2.180: 把 0.5.19 的能力位整理成一组 kwargs，空值不下发 ----
    _adv = {}
    for _k in ("swiglu_quant", "plato_key", "upscaler"):
        _v = str(conf.get(_k) or "").strip()
        if _v:
            _adv[_k] = _v
    # v2.222: 稀疏注意力细调 + 资源预算。一采二采都吃，但 spark_reblock_reuse 的
    # 自动取值不同（见下），所以二采另建一份 _adv2。
    _adv2 = {}
    for _k in ("spark_topk", "spark_warmup", "ram_budget", "spill_dir", "preload_codecs"):
        _v = str(conf.get(_k) or "").strip()
        if _v:
            _adv[_k] = _v
            _adv2[_k] = _v
    # v2.231: 只给二采。二采 1.99MP 的 activation 峰值会把 DiT 权重挤到
    # resident=24/50 并关掉 cuda_graph(实测 285 s/步 vs 理论 132 s/步)。
    # refiner 常驻 host RAM 后腾出的显存用于抬高权重驻留比；一采 0.50MP 已 50/50
    # 常驻 + cuda_graph ON，无需干预。
    _rres = str(conf.get("refiner_residency") or "").strip()
    if _rres:
        _adv2["refiner_residency"] = _rres
    _reblock = str(conf.get("spark_reblock_reuse") or "").strip()
    if _reblock:
        _adv["spark_reblock_reuse"] = _reblock
        _adv2["spark_reblock_reuse"] = _reblock
    elif int(conf.get("refine_steps") or 0) <= 4:
        # 官方口径：steps<=4 时块排序跨窗复用会让稀疏块排序在窗与窗之间漂，
        # 主体/背景连续性先被带偏。二采默认 3 步，属下限区间，这里只给二采下发 off。
        _adv2["spark_reblock_reuse"] = "off"
    # v2.215: Spectral Tracing 只给一采（草稿）。二采是精修，粗到细会毁细节，永远不下发。
    _spectral1 = str(conf.get("spectral") or "").strip()
    if str(conf.get("canvas") or "").strip():
        _adv["canvas"] = str(conf["canvas"]).strip()
        if str(conf.get("canvas_mask") or "").strip():
            _adv["mask"] = str(conf["canvas_mask"]).strip()
        _adv["canvas_denoise"] = float(conf.get("canvas_denoise") or 0.0) or 0.35
    _sampler1 = str(conf.get("sampler_1st") or "lcm")
    _sampler2 = str(conf.get("sampler_2nd") or "euler")
    if _sampler2 not in ("euler", "lcm"):
        # request.safetensors 的 step_noise 行只按 euler/lcm 的调度打包
        # (refine_request.build_request: lcm 取 len(sigmas)-2，其余非 lcm 置 0)。
        # 别的采样器在二采会拿到空噪声行，宁可在档内退回 euler 也不出错片。
        log(f"[H3 Tela] ⚠️ 2采不支持 sampler={_sampler2}，本段二采仍用 euler")
        _sampler2 = "euler"
    if _adv or _sampler1 != "lcm" or _sampler2 != "euler":
        log(f"[H3 Tela] 能力位: sampler {_sampler1}/{_sampler2} "
            f"{' '.join(f'{k}={v}' for k, v in _adv.items()) or '(无)'}")

    # ---- v2.182: 一采 knots。留空 = Pika 官方 6 步曲线（0.5.18 原配方，逐位不变）----
    _knots1 = str(conf.get("first_knots") or "").strip()
    if not _knots1:
        _knots1 = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
    _knots1_steps = max(0, len([x for x in _knots1.split(",") if x.strip()]) - 1)
    if _knots1_steps != 6:
        log(f"[H3 Tela] 一采 knots 已覆盖: {_knots1_steps} 步（Pika LoRA 是 6 步蒸馏契约，"
            f"少步会让构图/光影偏离训练分布，只在明确要换档时用）")

    # ---- 1st pass: Pika schedule (default 6 steps), empty latent ----
    def _first_pass(_audio, _mode):
        return native["generate_latent"](
            conf["checkpoint"], prompt, (w1, h1, frames), int(seed), conf["vram_budget"],
            _sampler1, _knots1,
            (pika_lora,), images, None, _audio,
            preview=False, video_shift=float(conf["video_shift"]), audio_mode=_mode,
            text_encoder=conf["text_encoder"], video_vae=conf["video_vae"], audio_vae=conf["audio_vae"],
            spectral=_spectral1 or None,
            **_adv,
        )

    try:
        latent1, audio1, _preview = _first_pass(lip_audio, audio_mode)
    except Exception as _forced_err:
        if lip_audio is None:
            raise
        # 引擎不接受这条强制音轨时不要在成片里留哑巴口型: 大声记日志, 退回旧行为
        # (generate)让本次渲染继续, 但明确标注本段口型未与 lip_voice 同步。
        log(f"[H3 Tela] ⚠️ 强制音频一采失败({type(_forced_err).__name__}: {_forced_err}) "
            f"→ 退回 audio_mode=generate, 本段口型不与输入音频同步 "
            f"(如反复出现请设 BSAI_TELA_FORCE_LIP_AUDIO=0 并反馈日志)")
        latent1, audio1, _preview = _first_pass(None, "generate")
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
                audio_latent = native["align_audio_latent"](audio_latent, frames)
                log(f"[H3 Tela] 音频 latent: {tuple(audio_latent.shape)}")
            except Exception as exc:
                log(f"[H3 Tela] 音频编码失败(本段将走静音/后处理): {exc}")
                audio_latent = None

    # ---- 2nd pass: Tela refine (euler 3 steps, denoise 0.2, TaoMate 0.75) ----
    if positive is None:
        raise RuntimeError("BSAI Tela: 2采需要 H3 positive conditioning")
    sigmas = native["simple_refine_sigmas"](int(conf["refine_steps"]), float(conf["refine_denoise"]),
                                         float(conf["video_shift"]))
    # v2.231: 二采用独立显存预算（默认 16gb）。工厂进程内 ComfyUI 还占着显存，
    # auto 会让引擎误判可用量、把 DiT 权重挤成流式；显式预算让它提前分块、
    # 权重全常驻。留空则回退 vram_budget。
    _rvb = str(conf.get("refine_vram_budget") or "").strip() or conf["vram_budget"]
    if _rvb != str(conf["vram_budget"]):
        log(f"[H3 Tela] 二采显存预算: {_rvb} (一采/vram_budget={conf['vram_budget']}), "
            f"refiner={conf.get('refiner_residency') or 'auto'}")
    refined = native["refine_latent"](
        video_up, audio_latent,
        _strip_keyframes(positive),
        conf["checkpoint"], (taomate_lora,), _sampler2, sigmas, int(seed), _rvb,
        **_adv2,
    )
    video_out = refined["samples"]
    log(f"[H3 Tela] 2采完成: video latent {tuple(video_out.shape)} "
        f"(euler {int(conf['refine_steps'])} 步, denoise {float(conf['refine_denoise']):.2f}, "
        f"TaoMate {_taomate_w:.2f})")

    if audio_latent is None:
        audio_latent = torch.zeros((1, 32, 2, native["h3_audio_steps"](frames)), dtype=video_out.dtype)

    return {
        "samples": comfy.nested_tensor.NestedTensor(
            (video_out.to(torch.float16 if video_out.dtype == torch.float16 else video_out.dtype),
             audio_latent.to(video_out.dtype))
        ),
    }
