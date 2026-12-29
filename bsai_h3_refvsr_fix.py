"""BSAI-TaoMate-RefVSR-FIX —— 电影工厂「局部细节修复」档内核。

对应渲染管道档：`BSAI-TaoMate-RefVSR-FIX 局部修复 (SAM3追踪 + 低噪区域重绘)`

来源（教程 + 作者工作流）：
  · B站《H3口播带货强力帮手-局部细节修复，产品细节更真实》BV1kNS3zGEjq
  · 工作流 `G:\\Taomate局部修复\\工作流\\TaoMate-H3-细节修复.json`
    （ComfyUI-Arbor 的 `Arbor_H3RegionRedraw` 单节点契约：
       SAM3 文本跟踪 → 掩膜 → 参考图 → 低噪区域重绘 → 贴回）
  · 权重 `checkpoints/sam3.1_multiplex_fp16.safetensors`（SAM3.1 multiplex，
    文本提示跟踪）+ `loras/.../TaoMate-RefVSR-1550-raw-PCA-r16.safetensors`
    （RefVSR 细节还原 LoRA，rank16）

本档在**段内就地**修：每段采样完成后，把该段 latent 解码成像素 →
SAM3 按文本提示跟踪主体（默认 "product"）→ 只在该主体掩膜内做
H3 低噪重绘（**不裁切**，整幅上下文仍在，画面一致性天然保持）→ 写回 latent。
掩膜外的 latent 一个数都不动（denoise_mask=0），因此构图/背景/接缝全部原样。

与教程工作流的口径对应关系：
  · ManualSigmas `0.5, 0.324324369430542, 0.0` → DEFAULTS["sigmas"] 起点与终点（v2.295 起
    在两端之间补一个 0.16 结点变 3 步：2 步 euler 从 0.324 一步踏到 0，发丝/皮肤停在蜡质；
    补结点后同一 LoRA 强度下高频细节明显上来，实测窗口耗时 +35%）
  · KSamplerSelect `euler`                        → DEFAULTS["sampler"]
  · LoraLoaderModelOnly 强度 `1.0`                → DEFAULTS["lora_strength"]
  · 重绘提示词（"Restore natural detail and clarity...") → DEFAULTS["redraw_prompt"]
  · SAM3 detection_threshold/max_objects/detect_interval `0.5 / 4 / 1`
    → DEFAULTS["detection_threshold" / "max_objects" / "detect_interval"]
  · 音频一律锁定（noise_mask=0），与教程"不接 audio"等价。

与教程的**必要差异**（工厂内嵌带来，不是降级）：
  · 教程用 Arbor 单节点 + 外部参考图裁剪；工厂里参考图条件已经在该段的
    ref2va conditioning 里（@imgN 引用），本档直接复用同一份 conditioning，
    不再另接 subject_references，避免两套参考图打架。
  · 教程逐条导出视频；工厂按段内就地修，不额外落盘中间片。

外部依赖全部为「本机已具备即可跑，缺失时开工前明确报错」：
  · ComfyUI 原生 SAM3 节点（comfy_extras/nodes_sam3.py，SAM3_VideoTrack /
    SAM3_TrackToMask）—— 核心自带，无需第三方插件
  · checkpoints 里的 SAM3.1 multiplex 权重
  · loras 里的 TaoMate-RefVSR LoRA
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import torch

LOG = logging.getLogger("BSAI.H3.RefVSRFix")

# ---------------------------------------------------------------- 档位默认值
# 口径只由插件自身提供：外部同名环境变量仅用于临时 A/B 对照（优先）。
# 权重按「链」写：目录层级换过/中文子目录都能命中，命中不到就明确报错。
SAM3_CHECKPOINT_CHAIN = (
    "sam3.1_multiplex_fp16.safetensors",
    "sam3.1_multiplex_bf16.safetensors",
)

REFVSR_LORA_CHAIN = (
    "TaoMate-RefVSR-1550-raw-PCA-r16.safetensors",
    "TaoMate-RefVSR-1550-raw-PCA-r32.safetensors",
)

DEFAULTS = {
    # SAM3 文本提示：口播带货 = 产品主体；也可以写成 "face" / "logo" / "口红"。
    "target_text": "product|person",
    # SAM3 检测阈值 / 最多跟踪目标数 / 检测间隔（教程工作流 0.5 / 4 / 1）
    "detection_threshold": 0.5,
    "max_objects": 4,
    "detect_interval": 1,
    # 跟踪分辨率（长边像素）。SAM3 显存/耗时随帧数与边长涨，720 足够锁产品，
    # 掩膜最终会映射到 latent 网格（1/16），更高分辨率不会带来更多信息。
    "track_long_side": 720,
    # 掩膜面积闸：太小 = 噪声误检，太大 = 整幅重绘（等于普通二采，没必要）。
    "min_mask_area_ratio": 0.002,
    "max_mask_area_ratio": 0.55,
    # 掩膜在 latent 网格上的膨胀/羽化（像素口径，会按 1/16 换算）
    "mask_dilate_px": 24,
    "mask_feather_px": 12,
    # 重绘窗口在主体包围盒外再放的余量（比例）—— 给模型一点上下文，避免边沿生硬
    "window_pad_ratio": 0.12,
    # 区域重绘曲线：教程 ManualSigmas 起点 0.5 / 终点 0（只做细节重建）。
    # v2.295: 教程原值只有 0.5 → 0.324 → 0 两步，末段一步从 σ0.324 直踏 0，
    # 真机上发丝成块、皮肤蜡质（085 实机 A/B：同 LoRA 强度下把中间结点补到 0.16
    # 变 3 步，发丝出现分组/分缝，全帧 lap_var 8s 帧 179→189、发区 hf350 0.317→0.326，
    # 无颗粒/无接缝、时域无尖峰；单个窗口耗时 +35%）。起点与 LoRA 强度仍守教程口径。
    "sigmas": (0.5, 0.34, 0.16, 0.0),
    "sampler": "euler",
    # TaoMate-RefVSR LoRA（教程 LoraLoaderModelOnly 强度 1.0）
    "lora_strength": 1.0,
    # v2.288: 同一颗 RefVSR 细节 LoRA 同时叠到**整帧二采**上（0 = 关）。
    # 理由（085 档61 实机取证 2026-12-27）：区域重绘只覆盖 SAM3 跟到的主体，
    # 皮肤/发丝/物体边缘仍停在「潜空间放大 + 2 步低噪」的固有软度——成片 5s 帧
    # 的高频能量只有纯插值的 1.55x（2s/8s 帧是 1.9~2.2x），肉眼即蜡质感。
    # 该 LoRA 是细节还原专用，挂在二采（σ0.44/2 步）上等于给全画幅补微纹理；
    # 不碰任何采样参数（步数/采样器/denoise/画布一律沿用面板）。
    # 0.7 是保守值：1.0 只在掩膜内的小窗口用，整帧用满强度容易出塑料感/过锐边。
    "refine_lora_strength": 0.7,
    # 区域重绘提示词（教程 Arbor_H3RegionRedraw 文本框原值）
    "redraw_prompt": (
        "Restore natural detail and clarity. Preserve the original content, style, "
        "framing, lighting, colors and motion. Use any reference images only for "
        "details that match the scene. Keep textures stable across frames without "
        "introducing new elements."
    ),
    # 单段 token 上限：超了不 abort，直接跳过本段修复（出原片），并在日志说清楚。
    # v2.280 起这个值是**单个窗口**的预算（整段会被拆成多个窗口）。
    "max_video_tokens": 210000,
    # 单段最多修几个窗口（主体分散时避免把整片都重绘一遍）
    "max_windows": 6,
    # v2.284: 超预算窗口沿长边二分时的重叠带（latent 像素，偶数对齐）。
    # 子块之间有重叠，接缝由 apply() 的羽化混合吃掉。
    # 取 8 而不是 16：重叠带会撑大每块面积（114 宽切两半 +16 = 73 宽，tokens
    # 从 233K 反弹到 295K），085 实测 16 会把 57×114 的主体切成 8 块、
    # 顶穿 max_windows=6 造成覆盖缺口；8 正好切成 4 块。
    "window_split_overlap": 8,
    # 段内修复最多跑几段（0 = 全部）。用于先拿一段验画质，再放开全片。
    "max_segments": 0,
    # v2.272: 认脚本里的「@图N（精修）」标记，只让被标注的参考图参与本段局部修复
    # （1 = 开，0 = 忽略标记、全部参考图都参与）。
    "ref_tag_pick": 1,
    # v2.296: 整帧像素域终清 —— 区域重绘只覆盖 SAM3 跟到的主体（30~40% 面积），
    # 画面其余部分仍停在「544p→latent 放大→2 步低噪」的固有限制上；实机取证
    # （2026-12-28，档61 3 步版）用户判定"整幅清晰度不够"。做法是在导出写帧前，
    # 整幅 4x 过采样（超分模型）再 area 降采样回原尺寸，把高频拉起来；纯像素域
    # 后处理，不动任何采样参数、不动 latent 几何、不动画布朝向。
    # 1 = 开，0 = 关。
    "polish_enable": 1,
    # 混合强度：1.0 = 全用超分结果（最锐），<1 与原始帧线性混合（更保守）。
    "polish_strength": 1.0,
    # 每批处理帧数：4x 过采样单帧 1920×1088→7680×4352，批太大会顶显存。
    "polish_chunk": 2,
}

# 终清用的超分模型链：按机上有啥命中（跨机可移植，命中不到就跳过并说明）
POLISH_MODEL_CHAIN = (
    "realesr-general-x4v3.pth",
    "4x_NMKD-Superscale-SP_178000_G.pth",
    "4x-UltraSharp.pth",
    "RealESRGAN_x4plus.pth",
    "RealESRGAN_x2plus.pth",
)
_POLISH_STATE = {"name": None, "model": None, "scale": 0, "miss": False}
_POLISH_LOG = {"frames": 0}

_SAM3_CACHE = {}
_LORA_CACHE = {}


# ---------------------------------------------------------------- 小工具
def _env_f(key, default, cast=float):
    raw = os.environ.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return cast(raw)
    except Exception:
        return default


def _active_config():
    """返回本轮生效口径（插件默认 + 临时 env 覆盖）。"""
    cfg = dict(DEFAULTS)
    cfg["target_text"] = str(_env_f("BSAI_REFVSR_FIX_TARGET", cfg["target_text"], str)) or "product|person"
    cfg["detection_threshold"] = _env_f("BSAI_REFVSR_FIX_THRESHOLD", cfg["detection_threshold"])
    cfg["max_objects"] = int(_env_f("BSAI_REFVSR_FIX_MAX_OBJECTS", cfg["max_objects"], int))
    cfg["detect_interval"] = int(_env_f("BSAI_REFVSR_FIX_DETECT_INTERVAL", cfg["detect_interval"], int))
    cfg["track_long_side"] = int(_env_f("BSAI_REFVSR_FIX_TRACK_SIDE", cfg["track_long_side"], int))
    cfg["lora_strength"] = _env_f("BSAI_REFVSR_FIX_LORA_STRENGTH", cfg["lora_strength"])
    cfg["refine_lora_strength"] = _env_f(
        "BSAI_REFVSR_FIX_LORA_REFINE", cfg["refine_lora_strength"])
    cfg["mask_dilate_px"] = int(_env_f("BSAI_REFVSR_FIX_DILATE", cfg["mask_dilate_px"], int))
    cfg["mask_feather_px"] = int(_env_f("BSAI_REFVSR_FIX_FEATHER", cfg["mask_feather_px"], int))
    cfg["max_segments"] = int(_env_f("BSAI_REFVSR_FIX_MAX_SEGMENTS", cfg["max_segments"], int))
    cfg["ref_tag_pick"] = int(_env_f("BSAI_REFVSR_FIX_REF_TAGS", cfg["ref_tag_pick"], int))
    cfg["polish_enable"] = int(_env_f("BSAI_REFVSR_FIX_POLISH", cfg["polish_enable"], int))
    cfg["polish_strength"] = _env_f(
        "BSAI_REFVSR_FIX_POLISH_STRENGTH", cfg["polish_strength"])
    cfg["polish_chunk"] = int(_env_f("BSAI_REFVSR_FIX_POLISH_CHUNK", cfg["polish_chunk"], int))
    # v2.302: 单窗 tokens 上限 + 窗数上限也开放 env 覆盖。
    # 24GB 卡上 DiT 整块驻留(19.5GB)时，205k tokens/窗的 activation 会把 free 压到
    # 4GB 以内并触发分配器抖动 —— 实测窗口1 首步 2406s、第二步 26min 仍未收尾；
    # 把单窗预算降到 ~105k 后 activation 减半，窗口数变多但每窗步时回到分钟级。
    cfg["max_video_tokens"] = int(_env_f(
        "BSAI_REFVSR_FIX_MAX_TOKENS", cfg["max_video_tokens"], int))
    cfg["max_windows"] = int(_env_f(
        "BSAI_REFVSR_FIX_MAX_WINDOWS", cfg["max_windows"], int))
    raw_sig = os.environ.get("BSAI_REFVSR_FIX_SIGMAS")
    if raw_sig and raw_sig.strip():
        try:
            vals = [float(v) for v in raw_sig.replace("，", ",").split(",") if v.strip()]
            if len(vals) >= 2:
                cfg["sigmas"] = tuple(vals)
        except Exception:
            pass
    return cfg


def _log(msg):
    print(f"[H3 RefVSR-FIX] {msg}", flush=True)


# ---------------------------------------------------------------- 权重解析
def _match_filename(folder_key, chain):
    """按 basename 在 ComfyUI 的某个模型目录里匹配候选文件（大小写/子目录都容忍）。"""
    import folder_paths

    try:
        names = folder_paths.get_filename_list(folder_key) or []
    except Exception:
        names = []
    lower_chain = [c.lower() for c in chain]

    # ① 先精确匹配（同名文件，目录不限）
    for cand in lower_chain:
        for name in names:
            base = str(name).replace("\\", "/").split("/")[-1].lower()
            if base == cand:
                return str(name), folder_paths.get_full_path(folder_key, name)
    # ② 再按链顺序做前缀/包含匹配（版本号变了也能命中，但不许乱命中）
    for cand in lower_chain:
        stem = os.path.splitext(cand)[0]
        for name in names:
            base = str(name).replace("\\", "/").split("/")[-1].lower()
            if stem in base:
                return str(name), folder_paths.get_full_path(folder_key, name)
    return None, None


def resolve_sam3_checkpoint():
    """SAM3.1 multiplex 权重（checkpoints 目录）。返回 (name, abs_path) 或 (None, None)。"""
    return _match_filename("checkpoints", SAM3_CHECKPOINT_CHAIN)


def resolve_refvsr_lora():
    """TaoMate-RefVSR LoRA（loras 目录，允许 H3/H3加速/TaoMate 这类子目录）。"""
    return _match_filename("loras", REFVSR_LORA_CHAIN)


def available():
    return unavailable_reason() is None


_UNAVAILABLE = None


def unavailable_reason(reset=False):
    """缺件原因（None = 齐了）。结果缓存，reset=True 时重算。"""
    global _UNAVAILABLE
    if reset:
        _UNAVAILABLE = None
    if _UNAVAILABLE is not None:
        return _UNAVAILABLE or None
    try:
        sam3_name, sam3_path = resolve_sam3_checkpoint()
        if not sam3_path:
            _UNAVAILABLE = ("checkpoints 下找不到 SAM3.1 multiplex 权重（候选："
                            + " / ".join(SAM3_CHECKPOINT_CHAIN) + "）")
            return _UNAVAILABLE
        lora_name, lora_path = resolve_refvsr_lora()
        if not lora_path:
            _UNAVAILABLE = ("loras 下找不到 TaoMate-RefVSR LoRA（候选："
                            + " / ".join(REFVSR_LORA_CHAIN) + "）")
            return _UNAVAILABLE
        try:
            from comfy_extras.nodes_sam3 import SAM3_VideoTrack, SAM3_TrackToMask  # noqa: F401
        except Exception as exc:  # 核心自带节点缺失 = ComfyUI 版本太老
            _UNAVAILABLE = f"ComfyUI 原生 SAM3 节点不可用（comfy_extras/nodes_sam3.py）：{exc}"
            return _UNAVAILABLE
    except Exception as exc:
        _UNAVAILABLE = f"依赖自检异常：{type(exc).__name__}: {exc}"
        return _UNAVAILABLE
    _UNAVAILABLE = ""
    return None


def preflight():
    """开工前校验：返回 (ok, why)。缺件当场返回，不让几十段长跑在段尾才炸。"""
    why = unavailable_reason(reset=True)
    if why:
        return False, why
    sam3_name, sam3_path = resolve_sam3_checkpoint()
    lora_name, lora_path = resolve_refvsr_lora()
    return True, (f"SAM3={sam3_name} ({os.path.getsize(sam3_path) / (1 << 30):.2f}GB) | "
                  f"LoRA={lora_name} ({os.path.getsize(lora_path) / (1 << 20):.0f}MB)")


# ---------------------------------------------------------------- SAM3 装载
def _sam3_bundle():
    """装载（并缓存）SAM3.1 multiplex 的 (MODEL, CLIP)。失败抛异常由调用方记录。"""
    name, path = resolve_sam3_checkpoint()
    if not path:
        raise FileNotFoundError("SAM3.1 multiplex 权重缺失")
    key = path
    cached = _SAM3_CACHE.get(key)
    if cached is not None:
        return cached
    import comfy.sd
    import folder_paths

    _log(f"装载 SAM3.1 multiplex：{name}")
    out = comfy.sd.load_checkpoint_guess_config(
        path,
        output_vae=False,
        output_clip=True,
        output_clipvision=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        output_model=True,
    )
    model, clip = out[0], out[1]
    if model is None or clip is None:
        raise RuntimeError(f"SAM3 权重装载不完整（model={model is not None}, clip={clip is not None}）")
    _SAM3_CACHE[key] = (model, clip)
    return model, clip


def _text_conditioning(clip, text):
    """SAM3 文本提示 → conditioning（与教程 CLIPTextEncode 同口径）。"""
    tokens = clip.tokenize(str(text or "product"))
    cond = clip.encode_from_tokens_scheduled(tokens)
    if not cond:
        raise RuntimeError("SAM3 文本编码返回空 conditioning")
    return cond


# ---------------------------------------------------------------- latent 工具
def _is_nested(x):
    try:
        import comfy.nested_tensor as _nt
        return isinstance(x, _nt.NestedTensor)
    except Exception:
        return False


def _extract_members(samples):
    if _is_nested(samples):
        return list(samples.unbind()), True
    return [samples], False


def _wrap_members(members, was_nested):
    if was_nested:
        import comfy.nested_tensor as _nt
        return _nt.NestedTensor(members)
    return members[0]


def _decode_video_frames(vae, video_latent):
    """视频 latent [B,C,T,h,w] → 像素 [T,H,W,3]（0..1, float32, CPU）。

    v2.294 真机取证（2026-12-27）：H3 VideoVAE 的 decode 实际返回
    **[B, T, H, W, C]**（通道在最后），而旧实现按 [B,C,T,H,W] 认 `shape[1]`
    当通道数、用 `out[:, :3]` 去截通道 —— 在 `shape[1]=T=243` 上截成 3，
    把 243 帧砍成 3 帧，再 movedim 得到 `(243,1920,3,3)` 这种「1920 高 3 宽」
    的畸形张量。SAM3 就在这个 3 像素宽的竖条上做文本跟踪，于是
    「提示 person 覆盖 0.00%」、掩膜画到哪全靠运气 —— 档61 的局部重绘
    一直是错位的。这里按真实布局解码，并保留对 [B,C,T,H,W] 的兼容。
    """
    v = video_latent
    if v.dim() == 4:  # 老 4D 口径兜底
        v = v.unsqueeze(2)
    out = vae.decode(v.to(torch.float32))
    try:
        _log(f"[decode] vae.decode -> {tuple(int(s) for s in out.shape)}"
             f"（latent {tuple(int(s) for s in v.shape)}）")
    except Exception:
        pass
    out = out.detach().to(torch.float32)
    if out.dim() == 5:
        if int(out.shape[-1]) in (1, 3):
            # 真机口径 [B,T,H,W,C]
            b, t, h, w, c = [int(s) for s in out.shape]
            out = out.reshape(b * t, h, w, c)
        elif int(out.shape[1]) in (1, 3):
            # 兼容 [B,C,T,H,W]
            b, c, t, h, w = [int(s) for s in out.shape]
            out = out.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c)
        else:
            # 未知 5D：倒数第三维当 T、最后两维当 H/W、中间一维当通道
            b, t, h, w, c = [int(s) for s in out.shape]
            out = out.reshape(b * t, h, w, c)
    elif out.dim() == 4:
        if int(out.shape[-1]) not in (1, 3):
            out = out.movedim(1, -1)  # [T,C,H,W] -> [T,H,W,C]
    if int(out.shape[-1]) > 3:
        out = out[..., :3]
    elif int(out.shape[-1]) == 1:
        out = out.repeat(1, 1, 1, 3)
    return out.clamp(0.0, 1.0).contiguous()  # [T,H,W,3]


_CACHE291_HINT_KEYS_UNUSED = None  # 占位，避免与空间分块模块的常量混淆

# v2.294: 单提示整段 0% 时的同义词兜底（真机 "person" 0.00% / 探针 32%）
_PROMPT_SYNONYMS = {
    "person": ("human", "woman", "man", "people"),
    "people": ("person", "human"),
    "face": ("head", "skin", "person"),
    "woman": ("person", "girl", "lady"),
    "girl": ("woman", "person"),
    "product": ("bottle", "package", "item"),
    "bottle": ("jar", "product"),
}


def _resize_for_track(frames, long_side):
    """把帧序列缩到跟踪分辨率（保持比例，长边 = long_side）。

    v2.294: 布局自适应 —— 真机出现过 [T,C,H,W] 与 [T,H,W,C] 两种口径混用，
    旧实现固定按 [T,H,W,C] 取 h/w，遇到 [T,C,H,W] 会把 h 当成 3 通道数，
    算出 16 像素宽的竖条，SAM3 在竖条上自然「提示 person 覆盖 0.00%」。
    这里统一先归一成 [T,C,H,W] 再比对，最后按入参布局还原。
    """
    if frames.dim() != 4:
        return frames
    ch_last = int(frames.shape[-1]) == 3 or int(frames.shape[-1]) == 1
    x = frames.movedim(-1, 1) if ch_last else frames  # [T,C,H,W]
    n, c, h, w = [int(v) for v in x.shape]
    m = max(h, w)
    if m <= int(long_side) or int(long_side) <= 0:
        return frames
    scale = float(long_side) / float(m)
    th = max(16, int(round(h * scale / 16.0)) * 16)
    tw = max(16, int(round(w * scale / 16.0)) * 16)
    y = torch.nn.functional.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
    # SAM3 视频节点只吃 [T,H,W,C]，所以无论入参布局都统一还原成通道在后
    return y.movedim(1, -1).contiguous()


def _track_masks(frames, cfg, tag=""):
    """SAM3 文本跟踪 → 掩膜 [T,H,W]（0..1）。失败抛异常由调用方兜住。

    v2.289: `target_text` 支持用 `|` 写多个提示（如 "product|person"），
    逐个跟踪后取并集 —— 产品被修好但人脸仍是蜡质时用得上；默认仍是单个
    "product"，不改教程口径。
    """
    from comfy_extras.nodes_sam3 import SAM3_VideoTrack, SAM3_TrackToMask

    model, clip = _sam3_bundle()
    images = _resize_for_track(frames, int(cfg["track_long_side"]))
    prompts = [p.strip() for p in str(cfg["target_text"]).split("|") if p.strip()] or ["product"]
    _log(f"{tag} SAM3 跟踪：{int(images.shape[0])} 帧 @ {int(images.shape[2])}x{int(images.shape[1])}"
         f"（原帧 {tuple(int(v) for v in frames.shape)}，跟踪张量 {tuple(int(v) for v in images.shape)}）"
         f"，提示 \"{'|'.join(prompts)}\"，阈值 {cfg['detection_threshold']}")
    acc = None
    for prompt in prompts:
        best = None
        best_cov = -1.0
        best_name = prompt
        # v2.294: 单提示在真机上可能整段 0%（口径/词表差异）。命中过弱时按同义词
        # 再试一轮，取覆盖率最大的那条 —— 不给用户加开关，也不改教程口径。
        for name in [prompt] + [s for s in _PROMPT_SYNONYMS.get(prompt, ()) if s != prompt]:
            cond = _text_conditioning(clip, name)
            out = SAM3_VideoTrack.execute(
                images=images,
                model=model,
                conditioning=cond,
                detection_threshold=float(cfg["detection_threshold"]),
                max_objects=int(cfg["max_objects"]),
                detect_interval=int(cfg["detect_interval"]),
            )
            track_data = out[0]
            mask_out = SAM3_TrackToMask.execute(track_data=track_data, object_indices="")[0]
            part = mask_out.detach().to(torch.float32)
            if part.dim() == 4:
                part = part[:, 0]
            cov = float((part > 0.5).float().mean())
            if cov > best_cov:
                best, best_cov, best_name = part, cov, name
            if cov >= 0.05:
                break
        part = best
        # 跟踪分辨率 → 原像素分辨率（帧布局可能是 [T,H,W,C] 或 [T,C,H,W]，
        # 目标尺寸按布局取正确的 H/W，别再拿 shape[1] 当高）
        tgt_h = int(frames.shape[-3] if int(frames.shape[-1]) in (1, 3) and frames.dim() == 4
                    else frames.shape[-2])
        tgt_w = int(frames.shape[-2] if int(frames.shape[-1]) in (1, 3) and frames.dim() == 4
                    else frames.shape[-1])
        if (int(part.shape[-2]), int(part.shape[-1])) != (tgt_h, tgt_w):
            part = torch.nn.functional.interpolate(
                part.unsqueeze(1), size=(tgt_h, tgt_w),
                mode="bilinear", align_corners=False).squeeze(1)
        part = part.clamp(0.0, 1.0).cpu()
        acc = part if acc is None else torch.maximum(acc, part)
        if len(prompts) > 1 or best_name != prompt:
            _log(f"{tag} SAM3 提示 \"{prompt}\""
                 + (f"（改用同义词 \"{best_name}\"）" if best_name != prompt else "")
                 + f" 覆盖 {float((part > 0.5).float().mean()):.2%}")
    return acc


def _latent_mask_from_frame_masks(frame_masks, t_lat, h_lat, w_lat, cfg):
    """帧掩膜 [T,H,W] → latent 网格掩膜 [1,1,T_lat,h_lat,w_lat]。

    H3 的 4 倍时序压缩下，一个 latent 行横跨约 4 帧（VAE 时钟 17k+5），
    所以每个 latent 行取「该行时间窗内掩膜的最大值」，宁大勿漏（漏了产品就会
    出现半修半糊的撕裂边）。
    """
    n = int(frame_masks.shape[0])
    if n < 1 or t_lat < 1:
        return None
    try:
        import cv2
    except Exception:
        cv2 = None

    rows = []
    for j in range(int(t_lat)):
        f0 = int(j * n / float(t_lat))
        f1 = max(f0 + 1, int((j + 1) * n / float(t_lat)))
        f1 = min(n, f1)
        seg = frame_masks[f0:f1]
        if seg.shape[0] < 1:
            seg = frame_masks[min(n - 1, f0):min(n, f0 + 1)]
        row = seg.max(dim=0).values  # [H,W]
        rows.append(row)
    stack = torch.stack(rows, 0)  # [T,H,W]

    if cv2 is not None:
        dil = max(1, int(round(float(cfg["mask_dilate_px"]) / 16.0)))
        if dil > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil * 2 + 1, dil * 2 + 1))
            stack = torch.from_numpy(np.stack([
                cv2.dilate(stack[i].numpy().astype(np.float32), k) for i in range(stack.shape[0])
            ], 0))
        blur = int(round(float(cfg["mask_feather_px"]) / 16.0))
        if blur > 0:
            ks = blur * 2 + 1
            stack = torch.from_numpy(np.stack([
                cv2.GaussianBlur(stack[i].numpy().astype(np.float32), (ks, ks), 0) for i in range(stack.shape[0])
            ], 0))
    # 映射到 latent 空间尺寸（逐行 area 缩放，保持"宁大勿漏"）
    if cv2 is not None:
        small = np.stack([
            cv2.resize(stack[i].numpy().astype(np.float32), (int(w_lat), int(h_lat)),
                       interpolation=cv2.INTER_AREA) for i in range(stack.shape[0])
        ], 0)
        m = torch.from_numpy(small)
    else:
        m = torch.nn.functional.interpolate(
            stack.unsqueeze(1), size=(int(h_lat), int(w_lat)), mode="area").squeeze(1)
    return m.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)  # [1,1,T,h,w]


def _region_window(frame_masks, h_lat, w_lat, cfg):
    """帧掩膜并集 → 潜空间重绘窗口 (x0, x1, y0, y1)，单位 = latent 网格。

    为什么只重绘窗口而不是整幅：24GB 卡上 1088p 全幅 2 步在 18 万 tokens 的
    历史实测里直接 abort（见 v2.261 注释）。窗口面积只跟主体占比走，产品类
    主体通常是画面的 5%~25%，tokens 落到 2~6 万，稳定跑得动。
    时间维不裁 —— 音频成员与视频成员必须保持同一 T，否则 AV 对齐崩。
    """
    n, h, w = [int(v) for v in frame_masks.shape]
    if n < 1:
        return None
    union = (frame_masks > 0.5).any(dim=0)  # [H,W]
    if not bool(union.any()):
        return None
    rows = torch.nonzero(union.any(dim=1), as_tuple=False).flatten()
    cols = torch.nonzero(union.any(dim=0), as_tuple=False).flatten()
    if rows.numel() < 1 or cols.numel() < 1:
        return None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1

    pad = float(cfg.get("window_pad_ratio", 0.12))
    ph = int(round((y1 - y0) * pad))
    pw = int(round((x1 - x0) * pad))
    y0, y1 = max(0, y0 - ph), min(h, y1 + ph)
    x0, x1 = max(0, x0 - pw), min(w, x1 + pw)

    # 像素 → latent 网格（保持比例），并对齐到偶数（H3 潜空间 patch 2x2）
    sy, sx = float(h_lat) / float(h), float(w_lat) / float(w)
    ly0 = max(0, int(np.floor(y0 * sy / 2.0)) * 2)
    ly1 = min(int(h_lat), int(np.ceil(y1 * sy / 2.0)) * 2)
    lx0 = max(0, int(np.floor(x0 * sx / 2.0)) * 2)
    lx1 = min(int(w_lat), int(np.ceil(x1 * sx / 2.0)) * 2)
    if ly1 - ly0 < 4 or lx1 - lx0 < 4:
        return None
    return (lx0, lx1, ly0, ly1)


def _region_windows(frame_masks, h_lat, w_lat, t_lat, cfg):
    """帧掩膜并集 → 若干**互不重叠**的重绘窗口（每个都在 token 预算内）。

    v2.280：真机 085 档61（107 帧、二采后 68x120）里，整段 tokens = 873K，
    旧实现用「整段包围盒」当窗口 → 一个窗口就 218K~873K，直接超预算被跳过，
    结果"一次没修"。现在按连通域拆窗：
      ① `cv2.connectedComponents` 取每个主体块的像素包围盒；
      ② 各自外扩 `window_pad_ratio`，再把相交/相邻的合并（同一主体别拆成两块）；
      ③ 换算到 latent 网格（偶数对齐），按 token 预算过滤，最多 `max_windows` 个，
         面积大的优先。
    返回 (windows, dropped)；windows 里每项是 (lx0, lx1, ly0, ly1)。
    时间维绝不裁 —— 音频成员要与视频成员同 T。
    """
    import cv2

    n, h, w = [int(v) for v in frame_masks.shape]
    if n < 1:
        return [], 0
    union = (frame_masks > 0.5).any(dim=0).to(torch.uint8).cpu().numpy()
    if not bool(union.any()):
        return [], 0
    num, _labels, stats, _cent = cv2.connectedComponentsWithStats(union, connectivity=8)
    pad = float(cfg.get("window_pad_ratio", 0.12))
    min_area = max(8, int(0.0004 * h * w))
    boxes = []
    for i in range(1, int(num)):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < min_area:
            continue  # 噪点/反光碎块，不值得单独开窗
        ph = int(round(bh * pad))
        pw = int(round(bw * pad))
        boxes.append([max(0, x - pw), max(0, y - ph),
                      min(w, x + bw + pw), min(h, y + bh + ph)])
    if not boxes:
        return [], 0

    # 相交/相邻的窗口合并（同一主体被掩膜断开时，别拆成两次重绘）
    merged_any = True
    while merged_any:
        merged_any = False
        kept = []
        for b in boxes:
            for o in kept:
                if not (b[2] < o[0] or o[2] < b[0] or b[3] < o[1] or o[3] < b[1]):
                    o[0] = min(o[0], b[0])
                    o[1] = min(o[1], b[1])
                    o[2] = max(o[2], b[2])
                    o[3] = max(o[3], b[3])
                    merged_any = True
                    break
            else:
                kept.append(b)
        boxes = kept

    sy, sx = float(h_lat) / float(h), float(w_lat) / float(w)
    budget = int(cfg["max_video_tokens"])
    maxw = max(1, int(cfg.get("max_windows", 6)))
    cand = []
    for x0, y0, x1, y1 in boxes:
        lx0 = max(0, int(np.floor(x0 * sx / 2.0)) * 2)
        lx1 = min(int(w_lat), int(np.ceil(x1 * sx / 2.0)) * 2)
        ly0 = max(0, int(np.floor(y0 * sy / 2.0)) * 2)
        ly1 = min(int(h_lat), int(np.ceil(y1 * sy / 2.0)) * 2)
        if lx1 - lx0 < 4 or ly1 - ly0 < 4:
            continue
        tok = int(t_lat) * (ly1 - ly0) * (lx1 - lx0)
        cand.append((tok, (lx0, lx1, ly0, ly1)))
    cand.sort(key=lambda p: -p[0])

    # v2.284 (2026-12-27, 085 期档61 真机): 产品特写里主体掩膜是一整团占满画面,
    # padding 后单窗 587,520 tokens 远超 budget, 旧实现只会「丢弃」→ 整段一次没修
    # (真机日志: "拆不出 token 预算内的重绘窗口 … 丢弃 1 块")。改为把超预算窗口
    # 沿长边二分(带 overlap)递归切到每块都 <= budget, 子块之间的接缝由 apply()
    # 的羽化混合吃掉。只切空间, 时间维仍然不裁(音频成员必须与视频同 T)。
    overlap = max(0, int(cfg.get("window_split_overlap", 8)))
    # 切分时的软上限：面积对齐 + 重叠带会让子块略超 budget（实测 213K vs 210K），
    # 只超一点就再切一刀只会白增窗口数。放 15% 软限，仍远低于二采实测跑得动的
    # 372K/块。硬上限仍是 budget×1.15。
    _soft_budget = int(budget * 1.15)

    def _split_win(win_, depth=0):
        x0_, x1_, y0_, y1_ = win_
        if int(t_lat) * (y1_ - y0_) * (x1_ - x0_) <= _soft_budget:
            return [win_]
        if depth >= 6:
            return []
        if (x1_ - x0_) >= (y1_ - y0_) and (x1_ - x0_) >= 8:
            mid = (x0_ + x1_) // 2
            mid -= mid % 2
            halves = ((x0_, min(x1_, mid + overlap), y0_, y1_),
                      (max(x0_, mid - overlap), x1_, y0_, y1_))
        elif (y1_ - y0_) >= 8:
            mid = (y0_ + y1_) // 2
            mid -= mid % 2
            halves = ((x0_, x1_, y0_, min(y1_, mid + overlap)),
                      (x0_, x1_, max(y0_, mid - overlap), y1_))
        else:
            return []
        out = []
        for sub in halves:
            if sub[1] - sub[0] < 4 or sub[3] - sub[2] < 4:
                continue
            out.extend(_split_win(sub, depth + 1))
        return out

    pieces = []
    for _tok, _win in cand:
        pieces.extend(_split_win(_win))
    seen, uniq = set(), []
    for _w in pieces:
        if _w in seen:
            continue
        seen.add(_w)
        uniq.append(_w)
    uniq.sort(key=lambda w_: -(int(t_lat) * (w_[3] - w_[2]) * (w_[1] - w_[0])))

    windows, dropped = [], 0
    for win in uniq:
        if len(windows) >= maxw:
            dropped += 1
            continue
        windows.append(win)
    return windows, dropped


def _denoise_mask_nested(video_mask, members):
    """视频掩膜 + 音频零掩膜 → 与 latent 成员数一致的 denoise_mask。"""
    masks = []
    for i, m in enumerate(members):
        if i == 0:
            masks.append(video_mask.to(device=m.device, dtype=torch.float32))
        elif i == 1:
            # 音频成员：4D/5D 都按"全 0 = 原样锁定"
            shape = (m.shape[0], 1, m.shape[2], m.shape[3]) if m.dim() >= 4 else (m.shape[0], 1)
            masks.append(torch.zeros(shape, device=m.device, dtype=torch.float32))
        else:
            masks.append(torch.zeros_like(m[:1, :1]))
    if len(masks) == 1:
        return masks[0]
    return _wrap_members(masks, was_nested=True)


# ---------------------------------------------------------------- LoRA
_STEP_CACHE_HINTS = ("liteca", "forecast", "teacache", "easycache", "cache_dit", "blockcache")


def _strip_step_caches(model):
    """裁掉「按步预测 / 跳步复用」类加速补丁（LiteCa 特征缓存、ForecastCache 等）。

    这类补丁是按 timestep 复用**主采样**那几步的预测结果。本档的重绘只有 2 步、
    窗口内 token 内容与主采样完全不同，一旦复用缓存就会拿错结果（表现为「跑了
    但画面没变」或出现块状脏面）。所以重绘用的 model 一定要把这类补丁摘掉。

    只改 clone 出来的副本（
    `model_options` / `transformer_options` / `patches_replace` 每层都换新 dict），
    主采样那条链路完全不受影响。识别不到就原样返回，不抛错。
    """
    try:
        m = model.clone()
    except Exception:
        return model, ""
    hits = []
    try:
        base = dict(getattr(m, "model_options", None) or {})
        options = dict(base.get("transformer_options") or {})
        for key in list(options.keys()):
            if any(h in str(key).lower() for h in _STEP_CACHE_HINTS):
                options.pop(key, None)
                hits.append(str(key))
        patch_replace = options.get("patches_replace")
        if isinstance(patch_replace, dict):
            new_replace = dict(patch_replace)
            dit = dict(new_replace.get("dit") or {})
            for key, wrapper in list(dit.items()):
                fn = getattr(wrapper, "func", wrapper)
                tag = f"{getattr(fn, '__module__', '')} {getattr(fn, '__qualname__', '')}".lower()
                if any(h in tag for h in _STEP_CACHE_HINTS):
                    dit.pop(key, None)
                    hits.append(f"dit:{key}")
            if dit or new_replace.get("dit"):
                new_replace["dit"] = dit
                options["patches_replace"] = new_replace
        base["transformer_options"] = options
        m.model_options = base
        # EasyCache / ForecastCache 是把「跳步」挂在 patcher 的 wrapper 上的
        # （WrappersMP.OUTER_SAMPLE / PREDICT_NOISE / DIFFUSION_MODEL，键名 easycache / forecast_cache），
        # 只删 transformer_options 里的持有者不够，wrapper 也要摘掉。
        wrappers = getattr(m, "wrappers", None)
        if isinstance(wrappers, dict):
            new_wrappers = {}
            for wtype, keyed in wrappers.items():
                if isinstance(keyed, dict):
                    kept = {}
                    for wkey, val in keyed.items():
                        if any(h in str(wkey).lower() for h in _STEP_CACHE_HINTS):
                            hits.append(f"wrap:{wtype}:{wkey}")
                        else:
                            kept[wkey] = val
                    new_wrappers[wtype] = kept
                else:
                    new_wrappers[wtype] = keyed
            m.wrappers = new_wrappers
    except Exception as exc:
        _log(f"⚠️ 剥离跳步缓存补丁失败（按原 model 继续）：{type(exc).__name__}: {exc}")
        return model, ""
    if hits:
        # 按命中类别汇总，便于判读「60 处」到底是 LiteCa 的逐块补丁还是连带摘错
        tally = {}
        for name in hits:
            key = "other"
            low = str(name).lower()
            for h in _STEP_CACHE_HINTS:
                if h in low:
                    key = h
                    break
            tally[key] = tally.get(key, 0) + 1
        detail = "/".join(f"{k} {v}" for k, v in sorted(tally.items()))
        return m, f"已剥离跳步缓存 {len(hits)} 处（{detail}）"
    return m, ""


def _load_refvsr_payload():
    """读一次 RefVSR LoRA（进程内缓存）。返回 (name, path, (lora, meta)) 或抛异常。"""
    name, path = resolve_refvsr_lora()
    if not path:
        raise FileNotFoundError("loras 下找不到 TaoMate-RefVSR LoRA")
    payload = _LORA_CACHE.get(path)
    if payload is None:
        import comfy.utils

        lora, meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        payload = (lora, meta)
        _LORA_CACHE[path] = payload
        _log(f"载入 TaoMate-RefVSR LoRA：{name}（{len(payload[0])} 张量）")
    return name, path, payload


def _apply_refvsr_lora(model, cfg):
    """把 TaoMate-RefVSR LoRA 叠到（clone 后的）区域重绘 model 上。失败返回原 model。"""
    name, path = resolve_refvsr_lora()
    if not path:
        return model, ""
    strength = float(cfg["lora_strength"])
    if abs(strength) < 1e-6:
        return model, ""
    try:
        import comfy.sd

        _name, path, (lora, meta) = _load_refvsr_payload()
        new_model, _ = comfy.sd.load_lora_for_models(
            model, None, lora, strength, 0, lora_metadata=meta)
        return new_model, f"{os.path.basename(path)}@{strength:.2f}"
    except Exception as exc:
        _log(f"⚠️ TaoMate-RefVSR LoRA 叠加失败（按无 LoRA 继续）：{type(exc).__name__}: {exc}")
        return model, ""


def apply_refine_lora(model, cfg=None):
    """v2.288: 把同一颗 RefVSR 细节 LoRA 叠到**整帧二采**模型上。

    调用点在 extender 的二采起步前（`_refine_model = model` 之前），因此只作用于
    二采：一采此时已经采样完。强度取 `refine_lora_strength`（插件默认 0.7，
    0 = 关）。返回 (model, 说明串)；任何异常都原样返回 model，不阻断渲染。
    """
    cfg = cfg if isinstance(cfg, dict) else _active_config()
    strength = float(cfg.get("refine_lora_strength") or 0.0)
    if abs(strength) < 1e-6:
        return model, ""
    try:
        import comfy.sd

        _name, path, (lora, meta) = _load_refvsr_payload()
        new_model, _ = comfy.sd.load_lora_for_models(
            model, None, lora, strength, 0, lora_metadata=meta)
        return new_model, f"{os.path.basename(path)}@{strength:.2f}（整帧二采）"
    except Exception as exc:
        _log(f"⚠️ 整帧二采 RefVSR 细节 LoRA 叠加失败（按无 LoRA 继续）："
             f"{type(exc).__name__}: {exc}")
        return model, ""


# ---------------------------------------------------------------- 采样
def _sample_region(model, conditioning, latent_samples, denoise_mask, sigmas, sampler_name, seed):
    """低噪区域重绘（img2img 语义：从 σ0.5 起把窗口重画一遍）。

    v2.271 关键改动：**不再依赖 denoise_mask**。
    实测（084 双加速工作流 clip1，243 帧 960×544）用 `denoise_mask` + `KSamplerX0Inpaint`
    时，H3 的 AV NestedTensor 拿不到逐成员掩膜，掩膜等于失效 → 整幅 latent 被按 σ0.5
    部分去噪，出片整帧彩色色块（"全片马赛克"）。现在改为：窗口整块正常采样，
    回来后在 latent 空间按掩膜**手工混合**，掩膜外逐位取自原 latent。

    与工厂 `_ff_temporal_sample_crop` 同一条 CFG 1.0 单前向口径（H3 蒸馏契约），
    区别只在这里必须喂**真噪声**：σ0.5 起点需要一个 ε，
    空噪声会让"加噪"退化成原图直通（等于没修）。
    """
    import comfy.sample as _csample
    import comfy.samplers as _cs
    import comfy.utils as _cu

    class _BasicGuider(_cs.CFGGuider):
        def set_conds(self, positive):
            self.inner_set_conds({"positive": positive})

    guider = _BasicGuider(model)
    guider.set_conds(conditioning)
    sampler = _cs.sampler_object(str(sampler_name or "euler"))
    noise = _csample.prepare_noise(latent_samples, int(seed))
    # 部分版本 NestedTensor.prepare_noise 返回 list（reset 过的老实现），统一回 NestedTensor
    if isinstance(noise, (list, tuple)):
        noise = _wrap_members(list(noise), was_nested=True)
    sig = torch.tensor([float(v) for v in sigmas], dtype=torch.float32)
    kwargs = {}
    if denoise_mask is not None:
        # 保留但默认不传：H3 的 AV NestedTensor 上掩膜不可靠（见函数说明）
        kwargs["denoise_mask"] = denoise_mask
    out = guider.sample(
        noise,
        latent_samples,
        sampler,
        sig,
        callback=None,
        disable_pbar=not _cu.PROGRESS_BAR_ENABLED,
        seed=int(seed),
        **kwargs,
    )
    if isinstance(out, dict):
        return out.get("samples", out)
    return out


# ---------------------------------------------------------------- 主入口
def apply(samples, conditioning, model, vae, seed=0, tag="clip", cfg=None, depth=0, protect_rows=0):
    """段内局部细节修复。

    参数:
      samples       : 本段最终 AV latent（NestedTensor(video, audio) 或单 tensor）
      conditioning  : 本段采样用的 ref2va 正条件（已含 @imgN 参考图）
      model         : 采样 model（本档会在 clone 上挂 RefVSR LoRA，不改本体）
      vae           : 视频 VAE（解码出跟踪用的像素）
      seed          : 噪声种子（与采样同源 + 偏移，保证可复现）
      tag           : 日志标签（clip1/clip2...）
    返回:
      成功 → {"samples": 修好的 latent, "report": {...}}
      跳过 → None（本段按原 latent 出片，原因已打印）
    """
    if vae is None:
        _log(f"{tag} 跳过：未接入视频 VAE（本档需要解码像素做 SAM3 跟踪）")
        return None
    cfg = cfg or _active_config()

    # v2.272: 脚本里写了「@图N（精修）」时，extender 会另编一份"只用那几张参考图"的
    # conditioning 塞在 cfg 里；重绘用这份，主采样那份不受影响。
    _pick_cond = cfg.get("ref_conditioning") if isinstance(cfg, dict) else None
    if _pick_cond:
        conditioning = _pick_cond
        _labels = cfg.get("ref_labels") or []
        _log(f"{tag} 局部修复参考图 = {'/'.join(str(v) for v in _labels) or '(subset)'}"
             f"（只用心标注的参考图，主采样仍用本段全部参考图）")

    members, was_nested = _extract_members(samples)
    if not members or members[0].dim() != 5:
        _log(f"{tag} 跳过：latent 不是 5D 视频 latent（shape={tuple(members[0].shape) if members else None}）")
        return None
    video = members[0]
    b, c, t_lat, h_lat, w_lat = [int(v) for v in video.shape]
    tokens = t_lat * h_lat * w_lat
    # v2.280: 整段大小不再决定"修不修" —— 只作日志信息。
    # 真机 107 帧段整段 873K tokens 必然超预算，但拆窗后单窗只有几万 tokens，
    # 所以预算闸放在 `_region_windows()` 里按窗口判。
    if tokens > int(cfg["max_video_tokens"]):
        _log(f"{tag} 整段 {t_lat}×{h_lat}×{w_lat} = {tokens} tokens 超过单窗预算 "
             f"{int(cfg['max_video_tokens'])}，改按连通域拆窗逐个重绘")

    # ① 解码像素（跟踪用；不写盘、不参与成片解码）
    try:
        frames = _decode_video_frames(vae, video)
    except Exception as exc:
        _log(f"{tag} 跳过：latent 解码失败 {type(exc).__name__}: {exc}")
        return None
    n_frames = int(frames.shape[0])
    if n_frames < 2:
        _log(f"{tag} 跳过：本段只有 {n_frames} 帧")
        return None

    # ② SAM3 文本跟踪
    try:
        frame_masks = _track_masks(frames, cfg, tag=tag)
    except Exception as exc:
        _log(f"{tag} 跳过：SAM3 跟踪失败 {type(exc).__name__}: {exc}")
        return None
    finally:
        try:
            import comfy.model_management as _mm
            _mm.soft_empty_cache()
        except Exception:
            pass

    # ③ 掩膜面积闸（太小=误检，太大=等于整段重绘）
    ratio = float(frame_masks.mean().item())
    if ratio < float(cfg["min_mask_area_ratio"]):
        _log(f"{tag} 跳过：跟踪到的「{cfg['target_text']}」占画面 {ratio:.3%} < "
             f"{float(cfg['min_mask_area_ratio']):.2%}（判为误检/没出现）")
        return None
    if ratio > float(cfg["max_mask_area_ratio"]):
        _log(f"{tag} 跳过：跟踪区域占画面 {ratio:.1%} > "
             f"{float(cfg['max_mask_area_ratio']):.0%}（等于整幅重绘，改用二采档更划算）")
        return None

    # ④ 掩膜 → latent 网格
    video_mask = _latent_mask_from_frame_masks(frame_masks, t_lat, h_lat, w_lat, cfg)
    if video_mask is None:
        _log(f"{tag} 跳过：掩膜映射到 latent 网格失败")
        return None

    # ⑤ 拆窗（v2.280）：按连通域拆成若干小窗口，逐个在预算内重绘。
    # 旧实现只取「整段包围盒」——主体分散时包围盒 = 整幅，一个窗口就 218K~873K
    # tokens 直接被跳过（真机 107 帧段一次都没修）。
    windows, dropped = _region_windows(frame_masks, h_lat, w_lat, t_lat, cfg)
    if not windows:
        _log(f"{tag} 跳过：拆不出 token 预算内的重绘窗口（{t_lat}×{h_lat}×{w_lat}，"
             f"单窗上限 {int(cfg['max_video_tokens'])}，丢弃 {dropped} 块）")
        return None
    if dropped:
        _log(f"{tag} 提示：{dropped} 块窗口超过单窗 token 预算 "
             f"{int(cfg['max_video_tokens'])} 或超过 max_windows={int(cfg.get('max_windows', 6))}，本次不修这些块")
    if len(windows) > 1:
        _log(f"{tag} 拆窗结果：{len(windows)} 块，单块 tokens "
             f"= {[int(t_lat) * (bx1 - bx0) * (by1 - by0) for (bx0, bx1, by0, by1) in windows]}"
             f"（上限 {int(cfg['max_video_tokens'])}，超预算块已沿长边二分切开，重叠 {int(cfg.get('window_split_overlap', 16))}）")

    # ⑥ 拆掉跳步缓存补丁 + 挂 RefVSR LoRA（都只改 clone，不污染本体）
    # v2.297 显存卫生：SAM3 跟踪用的整段像素帧（243 帧 1088p float32 ≈ 6.1GB）与
    # 逐帧掩膜（≈2GB）到这里已经用完了，必须显式释放再进窗口采样 —— 真机
    # （2026-12-28 03:05）保留它们时，24GB 卡上权重被换出，单个窗口的一步从
    # 40s 退化到 74 分钟（同一窗口 token 数完全一样，说明不是算力问题）。
    try:
        del frames
        del frame_masks
    except Exception:
        pass
    try:
        import gc as _gc
        import comfy.model_management as _mm2

        _gc.collect()
        _mm2.soft_empty_cache()
    except Exception:
        pass
    try:
        import comfy.model_management as _mm3

        _free_b = _mm3.get_free_memory()
        _log(f"{tag} 进窗口前显存: free={float(_free_b) / 1024 ** 3:.2f}GB（已释放跟踪像素）")
    except Exception:
        pass

    try:
        model_fix = model.clone()
    except Exception:
        model_fix = model
    model_fix, cache_note = _strip_step_caches(model_fix)
    model_fix, lora_note = _apply_refvsr_lora(model_fix, cfg)

    out_video = video.clone()
    _prot = int(protect_rows or 0)
    done, per_win, std_pairs = 0, [], []
    for _wi, (lx0, lx1, ly0, ly1) in enumerate(windows):
        sub_tokens = int(t_lat) * (ly1 - ly0) * (lx1 - lx0)
        sub_video = video[:, :, :, ly0:ly1, lx0:lx1].contiguous()
        sub_mask = video_mask[:, :, :, ly0:ly1, lx0:lx1].contiguous()
        # 一镜到底段头锁保护：段头若干行是段间接缝锚点，任何重绘都会破缝 → 强制 mask=0
        if _prot > 0 and sub_mask.shape[2] > _prot:
            sub_mask[:, :, :_prot] = 0.0
        if float(sub_mask.max().item()) <= 0.0:
            _log(f"{tag} 窗口{_wi + 1} 跳过：整块落在段头锁 {_prot} 行里（一镜到底接缝保护）")
            continue
        sub_samples = _wrap_members([sub_video] + list(members[1:]), was_nested)

        # ⑦ 低噪重绘（窗口整块 img2img，掩膜在 latent 空间手工混合）
        _log(f"{tag} 区域重绘 窗口{_wi + 1}/{len(windows)}：{lx1 - lx0}x{ly1 - ly0} "
             f"@ ({lx0},{ly0}) = {sub_tokens} tokens（整段 {tokens}）, "
             f"掩膜占整幅 {ratio:.1%}, σ={'/'.join(f'{v:g}' for v in cfg['sigmas'])}, "
             f"sampler={cfg['sampler']}, LoRA={lora_note or 'off'}, 贴回=latent混合"
             + (f", {cache_note}" if cache_note else ""))
        try:
            import comfy.model_management as _mmw

            _mmw.soft_empty_cache()   # v2.297: 窗口之间回收上一块的 activation 峰值
        except Exception:
            pass
        try:
            fixed = _sample_region(
                model_fix, conditioning, sub_samples, None,
                cfg["sigmas"], cfg["sampler"], int(seed) + _wi * 17,
            )
        except Exception as exc:
            _log(f"{tag} 窗口{_wi + 1} 重绘失败 {type(exc).__name__}: {exc}（这块按原 latent 保留）")
            continue
        if fixed is None:
            _log(f"{tag} 窗口{_wi + 1} 重绘返回空（这块按原 latent 保留）")
            continue

        # ⑧ 掩膜混合贴回（latent 空间：mask=1 取重绘结果，mask=0 逐位保留原 latent）
        fixed_members, _ = _extract_members(fixed)
        if not fixed_members or tuple(fixed_members[0].shape) != tuple(sub_video.shape):
            got = tuple(fixed_members[0].shape) if fixed_members else None
            _log(f"{tag} 窗口{_wi + 1} 形状不符（得到 {got}，期望 {tuple(sub_video.shape)}），跳过这块")
            continue
        fix_v = fixed_members[0].to(device=sub_video.device, dtype=torch.float32)
        m = sub_mask.to(device=sub_video.device, dtype=torch.float32)
        denom = m.sum().clamp(min=1e-6)
        base_v = sub_video.to(torch.float32)

        def _region_std(x, _m=m, _d=denom):
            mu = (x * _m).sum() / _d
            return float((((x - mu) ** 2) * _m).sum().div(_d).clamp(min=0).sqrt().item())

        std_o, std_f = _region_std(base_v), _region_std(fix_v)
        if std_o > 1e-6 and (std_f < std_o * 0.35 or std_f > std_o * 2.5):
            _log(f"{tag} 窗口{_wi + 1} 跳过：重绘区细节强度异常（原 {std_o:.4f} → 修后 {std_f:.4f}，"
                 f"疑被低噪重绘洗掉/放大），这块按原 latent 保留")
            continue

        blended_sub = base_v * (1.0 - m) + fix_v * m
        out_video[:, :, :, ly0:ly1, lx0:lx1] = blended_sub.to(out_video.dtype)
        done += 1
        std_pairs.append([round(std_o, 4), round(std_f, 4)])
        per_win.append([lx0, ly0, lx1, ly1, sub_tokens])

    if not done:
        _log(f"{tag} 跳过：{len(windows)} 个窗口全部未改成（原因见上）")
        return None

    # 音频成员一律取本段原始 latent（重绘只修画面细节，绝不动一采原声）
    out_members = [out_video] + list(members[1:])
    return {
        "samples": _wrap_members(out_members, was_nested),
        "report": {
            "frames": n_frames,
            "latent": [t_lat, h_lat, w_lat],
            "window": per_win[0][:4],
            "windows": per_win,
            "windows_done": done,
            "windows_total": len(windows),
            "tokens": sum(w[4] for w in per_win),
            "seg_tokens": tokens,
            "mask_ratio": ratio,
            "lora": lora_note,
            "sigmas": list(cfg["sigmas"]),
            "blend": "latent",
            "detail_std": std_pairs[0] if len(std_pairs) == 1 else None,
        },
    }


def summary_text(report):
    """一行可读摘要（给 extender 打日志用）。"""
    if not isinstance(report, dict):
        return "n/a"
    _std = report.get("detail_std") or []
    _nw = report.get("windows_total")
    _win = report.get("window")
    return (f"{report.get('frames')}帧 latent{report.get('latent')} "
            f"window={_win} {report.get('tokens')}tokens "
            + (f"窗口{report.get('windows_done')}/{_nw} " if _nw else "")
            + f"mask={float(report.get('mask_ratio') or 0):.1%} "
            f"σ={'/'.join(f'{v:g}' for v in (report.get('sigmas') or []))} "
            f"LoRA={report.get('lora') or 'off'} "
            f"贴回={report.get('blend') or 'legacy'}"
            + (f" 细节std={_std[0]:g}→{_std[1]:g}" if len(_std) == 2 else ""))


# ------------------------------------------------- v2.296 整帧像素域终清
def _run_cfg_from_extender():
    """取本档当前生效口径（extender 在分派档位时写入 `_FF_REFVSR_FIX_CFG`）。

    终清发生在同一轮渲染的导出写帧阶段，此时该全局仍指向本档口径；
    不是本档（或别的档位刚跑完）时返回 None，直接跳过。
    """
    for name, mod in list(sys.modules.items()):
        if name.endswith(".extender") and hasattr(mod, "_FF_REFVSR_FIX_CFG"):
            cfg = getattr(mod, "_FF_REFVSR_FIX_CFG", None)
            if isinstance(cfg, dict):
                return cfg
    return None


def _polish_model():
    """按链挑一个本机存在的超分模型并加载（只加载一次）。失败返回 (None, None)。"""
    if _POLISH_STATE["model"] is not None:
        return _POLISH_STATE["model"], _POLISH_STATE["name"]
    if _POLISH_STATE["miss"]:
        return None, None
    name, path = _match_filename("upscale_models", POLISH_MODEL_CHAIN)
    if not name:
        _POLISH_STATE["miss"] = True
        _log("整帧终清：upscale_models 里没有可用超分模型，跳过终清（成片仍按原样导出）")
        return None, None
    try:
        from comfy_extras.nodes_upscale_model import UpscaleModelLoader

        mdl = UpscaleModelLoader().load_model(name)[0]
    except Exception as exc:  # noqa: BLE001
        _POLISH_STATE["miss"] = True
        _log(f"整帧终清：加载超分模型 {name} 失败，跳过终清（{exc}）")
        return None, None
    _POLISH_STATE["model"] = mdl
    _POLISH_STATE["name"] = name
    _log(f"整帧终清：超分模型 {name} 加载完成")
    return mdl, name


def _polish_batch(mdl, part, strength):
    """对一批帧做 4x 过采样 → area 降采样 → 与原帧混合，返回同形状 float 帧。"""
    import torch
    import comfy.utils
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

    upscale = ImageUpscaleWithModel()
    base = part.detach().float().clamp(0.0, 1.0)
    h, w = int(base.shape[1]), int(base.shape[2])
    outs = []
    for f in range(int(base.shape[0])):
        img = base[f:f + 1]
        up = upscale.upscale(mdl, img)          # 末维通道的 float 帧，活动在 GPU
        if not torch.is_tensor(up):
            up = up[0]                          # NodeOutput
        up = comfy.utils.common_upscale(
            up.movedim(-1, 1), w, h, "area", "disabled"
        ).movedim(1, -1)
        if strength >= 0.999:
            outs.append(up.clamp(0.0, 1.0))
        else:
            outs.append((img + (up - img) * float(strength)).clamp(0.0, 1.0))
        del up
    if not outs:
        return base
    return torch.cat(outs, dim=0)


def polish_enabled():
    """终清是否对本轮生效：档61 在跑 + 开关打开 + 本机有模型。"""
    cfg = _run_cfg_from_extender()
    if not cfg:
        return False
    if not int(cfg.get("polish_enable", DEFAULTS["polish_enable"])):
        return False
    return True


def maybe_polish_frames(images):
    """导出写帧前的整帧终清入口（不是档61 / 关掉 / 缺模型时原样返回）。

    入参可以是 [T,H,W,3] float(0~1) 或 uint8；返回同形状、同 dtype 的帧。
    逐批处理，峰值显存按 `polish_chunk` 控制；任何异常都退回原始帧，绝不
    因为后处理把整次渲染搞挂。
    """
    import torch

    if images is None:
        return images
    if not polish_enabled():
        return images
    cfg = _run_cfg_from_extender() or dict(DEFAULTS)
    mdl, name = _polish_model()
    if mdl is None:
        return images
    was_u8 = images.dtype == torch.uint8
    src = images
    if was_u8:
        src = images.float().div_(255.0)
    if src.dim() != 4:
        return images
    n = int(src.shape[0])
    chunk = max(1, int(cfg.get("polish_chunk", DEFAULTS["polish_chunk"])))
    strength = float(cfg.get("polish_strength", DEFAULTS["polish_strength"]))
    out = []
    first = True
    for i in range(0, n, chunk):
        part = src[i:i + chunk]
        try:
            done = _polish_batch(mdl, part, strength)
        except Exception as exc:  # noqa: BLE001
            _log(f"整帧终清在第 {i} 帧处失败，改用原始帧继续（{exc}）")
            return images
        out.append(done)
        if first:
            _log(
                f"v2.296 整帧终清：模型={name} 4x 过采样→area 回 "
                f"{int(src.shape[2])}x{int(src.shape[1])}，强度={strength:.2f}，帧数={n}"
            )
            first = False
        del part
    out = torch.cat(out, dim=0)
    _POLISH_LOG["frames"] += n
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out
