
"""
Direct in-RAM MiniMax H3 motion-context chaining.

The previous clip's *sampled H3 AV latent* is not copied into the next
sampling latent. Its tail is attached as never-denoised temporal
conditioning rows, which is the mechanism H3 already uses for FL2VA
keyframes.

The implementation follows the public H3 Motion Context research by
NikoDemon80, but removes disk Save/Load because this workflow keeps clip A
and clip B in the same ComfyUI DAG.
"""
import inspect
import logging
import math

import torch
import node_helpers
import comfy.nested_tensor
import comfy.ldm.minimax.model as minimax_model

from .patch_motion_layout import (
    MC_KEY,
    MC_AUDIO_KEY,
    apply_patch as _apply_layout_patch,
    is_applied as _layout_patch_applied,
)
from .patch_motion_payload import (
    apply_patch as _apply_payload_patch,
    is_applied as _payload_patch_applied,
)
from .patch_h3_audio_row_order import (
    apply_patch as _apply_row_order_patch,
)

FPS = 24
AUDIO_HZ = 40.0
FRAME_RESCALE = 5.0 / 3.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

BUILD = "motion-context-ram-v14.23-native-api-compat-only"
_LOG = logging.getLogger("minimax_h3_tail_from_latent.motion_context")

# v14.595 (2026-12-16): 接缝逐区域 level_match 后处理开关。默认 False。
# 后端「BSAI level_match」档在 extend() 分支内置 True(经本模块句柄), 其余档位 False;
# 每轮 extend 入口由 extender 复位。disk 接缝校正流程只读此标志, 不反向 import extender。
SEAM_LEVEL_MATCH = False
# level_match 移植参数(对齐 NikoDemon80/ComfyUI-H3-Motion-Context level_match.py)。
_LEVEL_MATCH_CELLS = 12
_LEVEL_MATCH_GAIN_RANGE = (0.8, 1.25)



def _native_guide_api_supported():
    """Detect ComfyUI's native arbitrary MiniMax H3 guide API.

    Older builds expose PackedLayout(..., frame_count=...) and need the
    compatibility patches below. Newer builds removed frame_count and accept
    arbitrary resolved_frame_index values directly.
    """
    cls = getattr(minimax_model, "PackedLayout", None)
    if cls is None:
        return False
    try:
        params = inspect.signature(cls.__init__).parameters
    except Exception:
        return False
    return "frame_count" not in params


def _ensure_patches():
    # v14.80: the row-order guard is owner-agnostic and wraps whatever
    # extra_conds currently owns the site, so it must be applied on BOTH API
    # paths - including the native early-return below, which is exactly where
    # the third-party refs-only rebuild went unnoticed. Applied here (first
    # execution) rather than at import so it always ends up outermost.
    if not _apply_row_order_patch():
        _LOG.warning(
            "MiniMax H3 Motion Context RAM: could not install the payload "
            "row-order guard; keyframe/reference audio rows may mismatch the "
            "packed layout."
        )

    if _native_guide_api_supported():
        return "native"

    if not _layout_patch_applied():
        if not _apply_layout_patch():
            raise RuntimeError(
                "MiniMax H3 Motion Context RAM: could not enable interior H3 "
                "keyframe anchors. Check the ComfyUI log for a conflicting H3 "
                "custom-node patch."
            )
    if not _payload_patch_applied():
        if not _apply_payload_patch():
            raise RuntimeError(
                "MiniMax H3 Motion Context RAM: could not enable Ref2VA "
                "keyframe/reference coexistence. Check the ComfyUI log."
            )
    return "compat"


def _streams_from_latent(latent, name):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError(
            f"{name} must be a ComfyUI LATENT dict containing 'samples'."
        )

    samples = latent["samples"]

    if getattr(samples, "is_nested", False):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            f"{name} must be a MiniMax H3 joint AV latent, got {type(samples)!r}."
        )

    if len(parts) < 2:
        raise ValueError(f"{name} contains no H3 audio stream.")

    video, audio = parts[0], parts[1]

    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)

    if video.ndim != 5:
        raise ValueError(
            f"{name} video latent must be [B,C,T,H,W], got {tuple(video.shape)}."
        )
    if audio.ndim != 4:
        raise ValueError(
            f"{name} audio latent must be [B,C,2,T], got {tuple(audio.shape)}."
        )

    return video, audio


def _pixel_frames(latent_t):
    return sum(
        FRAME_PER_TOKEN[k % 5]
        for k in range(int(latent_t))
    )


def _step_offsets(latent_t):
    offsets = []
    acc = 0
    for k in range(int(latent_t)):
        offsets.append(acc)
        acc += FRAME_PER_TOKEN[k % 5]
    return offsets


def _steps_for_frames(frame_count):
    n = int(frame_count)
    steps = 0
    covered = 0
    while covered < n:
        covered += FRAME_PER_TOKEN[steps % 5]
        steps += 1
    return steps if covered == n else None



def _frames_from_video_t(video_t):
    """
    Exact H3 17k+5 inverse grid:
      video T 2,7,12,17,... -> frames 5,22,39,56,...
    """
    t = int(video_t)
    if t < 2 or (t - 2) % 5 != 0:
        raise ValueError(
            f"Invalid MiniMax H3 video latent T={t}; expected 2 mod 5."
        )
    return 5 + 17 * ((t - 2) // 5)


def _audio_t_for_frames(frame_count):
    # H3 audio latent runs at 40 Hz while target video runs at 24 fps.
    return int(round(float(frame_count) / float(FPS) * AUDIO_HZ))


def _video_tail_from_latent(context_latent, frame_count):
    video, _ = _streams_from_latent(
        context_latent, "context_latent"
    )
    total_t = int(video.shape[2])
    steps = _steps_for_frames(frame_count)

    if steps is None:
        raise ValueError(
            "MiniMax H3 Motion Context RAM: context length is not a whole "
            "number of H3 video latent steps."
        )
    if steps > total_t:
        raise ValueError(
            f"MiniMax H3 Motion Context RAM: need {steps} video latent steps, "
            f"previous clip only has {total_t}."
        )

    start = total_t - steps

    # H3 17k+5 clips and the offered context lengths are chosen so this is
    # cycle position 0. If not, the 1/4/4/4/4 frame-span phase is wrong.
    if start % 5 != 0:
        raise RuntimeError(
            "MiniMax H3 Motion Context RAM: previous latent/context length "
            f"phase mismatch (tail starts at cycle {start % 5})."
        )

    covered = _pixel_frames(steps)
    if covered != int(frame_count):
        raise RuntimeError(
            f"MiniMax H3 Motion Context RAM: {steps} latent steps cover "
            f"{covered} frames, expected {frame_count}."
        )

    blocks = [
        video[:1, :, start + k:start + k + 1].clone()
        for k in range(steps)
    ]
    offsets = _step_offsets(steps)
    return blocks, offsets, covered


def _audio_tail_from_latent(context_latent, audio_frames):
    video, audio = _streams_from_latent(
        context_latent, "context_latent"
    )

    total_t = int(audio.shape[-1])
    source_frames = _pixel_frames(int(video.shape[2]))

    # H3 rounds its 40 Hz audio latent grid upward. Keep the fractional
    # overhang so the carried audio's END is placed at its true sample time.
    overhang = total_t - FRAME_RESCALE * source_frames
    if not (0.0 <= overhang < 1.0):
        _LOG.warning(
            "MiniMax H3 Motion Context RAM: unexpected audio grid "
            "(%d audio steps for %d frames); ignoring overhang.",
            total_t, source_frames,
        )
        overhang = 0.0

    rt = int(round(
        int(audio_frames) / float(FPS) * AUDIO_HZ
    ))
    rt = min(rt, total_t)
    if rt < 1:
        raise ValueError(
            "MiniMax H3 Motion Context RAM: audio context window is empty."
        )

    tail = audio[:1, ..., total_t - rt:].clone()
    return tail, rt, float(overhang)


def _decode_video(vae, latent):
    video, _ = _streams_from_latent(latent, "samples")
    images = vae.decode(video)
    if images.ndim == 5:
        images = images.reshape(
            -1,
            images.shape[-3],
            images.shape[-2],
            images.shape[-1],
        )
    return images


def _decode_audio(audio_vae, latent):
    _, audio_latent = _streams_from_latent(latent, "samples")
    audio = audio_vae.decode(audio_latent).movedim(-1, 1)

    # Mirror ComfyUI's native H3 audio decode normalization.
    std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    audio = audio / std

    sr = int(
        getattr(
            audio_vae,
            "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 32000),
        )
    )
    return {"waveform": audio, "sample_rate": sr}


def _audio_exact_frames(audio, frames, fps=24.0):
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    wanted = max(0, int(round(
        float(frames) / float(fps) * sr
    )))

    if waveform.shape[-1] > wanted:
        waveform = waveform[..., :wanted]
    elif waveform.shape[-1] < wanted:
        # H3 normally rounds long, so this is only a defensive fallback.
        pad = wanted - waveform.shape[-1]
        waveform = torch.nn.functional.pad(
            waveform, (0, pad)
        )

    return {"waveform": waveform, "sample_rate": sr}


def _audio_trim_head(audio, trim_frames, fps=24.0):
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    cut = max(0, int(round(
        float(trim_frames) / float(fps) * sr
    )))
    if cut >= waveform.shape[-1]:
        raise ValueError(
            "MiniMax H3 Motion Context Join: audio head trim would remove "
            "the entire continued clip."
        )
    return {
        "waveform": waveform[..., cut:],
        "sample_rate": sr,
    }


def _concat_audio(a, b):
    wa = a["waveform"]
    wb = b["waveform"]
    sra = int(a["sample_rate"])
    srb = int(b["sample_rate"])

    if sra != srb:
        raise ValueError(
            f"MiniMax H3 Motion Context Join: audio sample-rate mismatch "
            f"{sra} vs {srb}."
        )

    if wa.shape[1] != wb.shape[1]:
        if wa.shape[1] == 1:
            wa = wa.repeat(1, wb.shape[1], 1)
        elif wb.shape[1] == 1:
            wb = wb.repeat(1, wa.shape[1], 1)
        else:
            raise ValueError(
                "MiniMax H3 Motion Context Join: audio channel mismatch."
            )

    return {
        "waveform": torch.cat([wa, wb], dim=-1),
        "sample_rate": sra,
    }


def _luma_map(frames):
    return (
        frames[..., 0] * 0.299
        + frames[..., 1] * 0.587
        + frames[..., 2] * 0.114
    )


def _luma_stats(frames):
    y = _luma_map(frames).detach().float().reshape(-1)
    if int(y.numel()) == 0:
        return 0.5, 0.1, 0.5
    return (
        float(y.mean().item()),
        float(y.std(unbiased=False).clamp_min(1e-5).item()),
        float(y.median().item()),
    )


def _photometric_match_segment(images, seam_frame, detect_window=4, end_frame=None):
    """
    Two-stage seam photometric correction.

    end_frame limits correction to one continuation segment. With end_frame=None
    the validated legacy Join keeps its previous whole-remainder behavior.
    """
    n = int(images.shape[0])
    seam = int(seam_frame)
    seg_end = n if end_frame is None else max(seam, min(n, int(end_frame)))
    if seam <= 0 or seam >= n or seg_end <= seam:
        return images

    win = max(1, int(detect_window))
    a0 = max(0, seam - win)
    a1 = seam
    b0 = seam
    b1 = min(seg_end, seam + win)
    if a1 <= a0 or b1 <= b0:
        return images

    ref = images[a0:a1]
    src = images[b0:b1]

    ref_mean, ref_std, ref_med = _luma_stats(ref)
    src_mean, src_std, src_med = _luma_stats(src)

    if abs(ref_mean - src_mean) < 0.008 and abs(ref_med - src_med) < 0.012:
        return images

    eps = 1e-4
    src_med_c = min(max(src_med, 0.05), 0.95)
    ref_med_c = min(max(ref_med, 0.05), 0.95)

    gamma_full = math.log(ref_med_c) / math.log(src_med_c)
    gamma_full = float(max(0.88, min(1.15, gamma_full)))

    src_y = _luma_map(src).detach().float()
    src_y_gamma = src_y.clamp(eps, 1.0).pow(gamma_full)
    gamma_mean = float(src_y_gamma.mean().item())
    if gamma_mean <= eps:
        return images

    gain_full = ref_mean / gamma_mean
    gain_full = float(max(0.88, min(1.12, gain_full)))

    corrected_std = float(
        (src_y_gamma * gain_full).std(unbiased=False).clamp_min(1e-5).item()
    )
    contrast_full = ref_std / corrected_std if corrected_std > eps else 1.0
    contrast_full = float(max(0.92, min(1.08, contrast_full)))

    global_strength = 0.55
    # v14.179 OOM 修复: 不再 clone 整段 + 一次性全段 float32(1920×1088×374帧
    # ≈9.4GB CPU 分配, 实测崩于 alloc_cpu.cpp:117)。改为就地分块写回,
    # 每块 8 帧 float32 峰值 ≈200MB, 校正语义与整段向量化完全一致。
    out = images
    _blk = 8
    _i0 = seam
    while _i0 < seg_end:
        _i1 = min(seg_end, _i0 + _blk)
        _seg = out[_i0:_i1]
        _rgb = _seg[..., :3].float()
        _y = _luma_map(_rgb)
        _y_full = _y.clamp(eps, 1.0).pow(gamma_full)
        _y_full = (_y_full - ref_mean) * contrast_full + ref_mean
        _y_full = _y_full * gain_full
        _seam_mean = gamma_mean * gain_full
        _off = ref_mean - _seam_mean
        _y_full = (_y_full + _off).clamp(0.0, 1.0)
        _delta = (_y_full - _y) * global_strength
        out[_i0:_i1, ..., :3] = (
            _rgb + _delta.unsqueeze(-1)
        ).clamp(0.0, 1.0).to(_seg.dtype)
        _i0 = _i1

    # Local first-3-frame seam stabilization.
    local_count = min(3, seg_end - seam)
    if local_count > 0:
        stable_start = min(seg_end, seam + local_count)
        stable_end = min(seg_end, stable_start + 4)
        if stable_end > stable_start:
            stable_mean, _, _ = _luma_stats(out[stable_start:stable_end])
        else:
            stable_mean = ref_mean

        local_mix = (0.10, 0.40, 0.75)
        for j in range(local_count):
            idx = seam + j
            frame = out[idx]
            rgb = frame[..., :3].float()
            y = _luma_map(rgb)
            current_mean = float(y.mean().item())
            t = local_mix[j]
            target_mean = ref_mean * (1.0 - t) + stable_mean * t
            offset = max(-0.060, min(0.060, float(target_mean - current_mean)))
            y_local = (y + offset).clamp(0.0, 1.0)
            delta = y_local - y
            frame_out = frame.clone()
            frame_out[..., :3] = (
                rgb + delta.unsqueeze(-1)
            ).clamp(0.0, 1.0).to(frame.dtype)
            out[idx] = frame_out

    # Validated +3.5% stable continuation lift. v14.179: 同 OOM 修复, 分块就地写回。
    tail_gain = 1.035
    tail_start = seam + 3
    if tail_start < seg_end:
        count = int(seg_end - tail_start)
        strength = torch.ones((count, 1, 1), device=out.device, dtype=torch.float32)
        if count >= 1:
            strength[0] = 1.0 / 3.0
        if count >= 2:
            strength[1] = 2.0 / 3.0

        _i0 = tail_start
        while _i0 < seg_end:
            _i1 = min(seg_end, _i0 + _blk)
            _tail = out[_i0:_i1]
            _rgb = _tail[..., :3].float()
            _y = _luma_map(_rgb)
            _y_lift = (_y * tail_gain).clamp(0.0, 1.0)
            _dlt = (_y_lift - _y) * strength[_i0 - tail_start:_i1 - tail_start]
            out[_i0:_i1, ..., :3] = (
                _rgb + _dlt.unsqueeze(-1)
            ).clamp(0.0, 1.0).to(_tail.dtype)
            _i0 = _i1

    return out


def _level_match_segment(previous_raw, current_raw, tail_n=4, head_n=64):
    """逐区域(粗网格)逐通道电平对齐接缝。

    参考 = 上段尾 tail_n 帧平均帧; 当前 = 本段头 head_n 帧逐帧。在 12 格粗网格上
    算 gain=ref/frame, 3x3 均值平滑, clip[0.8,1.25], 双线性放回原分辨率逐像素乘。
    只改电平、不改画面/动作; 就地分块写回, 窗口外帧不重写。
    移植自 NikoDemon80/ComfyUI-H3-Motion-Context level_match.py。
    """
    prev = previous_raw
    curr = current_raw
    pf = int(prev.shape[0])
    cf = int(curr.shape[0])
    tail = min(tail_n, pf)
    head = min(head_n, cf)
    if tail < 1 or head < 1:
        return curr

    ref = prev[pf - tail:].float().mean(dim=0)  # [H,W,C]
    H, W, C = ref.shape
    cells = _LEVEL_MATCH_CELLS
    if H >= W:
        gh, gw = cells, max(1, int(round(cells * W / H)))
    else:
        gw, gh = cells, max(1, int(round(cells * H / W)))

    eps = 1e-3 * float(ref.max().item())
    F = torch.nn.functional
    ref_chw = ref.permute(2, 0, 1).contiguous()
    ref_grid = F.adaptive_avg_pool2d(ref_chw.unsqueeze(0), (gh, gw))[0]
    lo, hi = _LEVEL_MATCH_GAIN_RANGE
    kernel = torch.ones(C, 1, 3, 3, device=ref.device, dtype=ref.dtype) / 9.0

    out = curr
    _blk = 8
    _i0 = 0
    while _i0 < head:
        _i1 = min(head, _i0 + _blk)
        seg = out[_i0:_i1]
        rgb = seg[..., :3].float()
        b = rgb.shape[0]
        for f in range(b):
            frame_chw = rgb[f].permute(2, 0, 1).contiguous()
            src_grid = F.adaptive_avg_pool2d(frame_chw.unsqueeze(0), (gh, gw))[0]
            gain = (ref_grid + eps) / (src_grid + eps)
            gain = gain.clamp(lo, hi)
            gain_p = gain.unsqueeze(0)
            gain_p = F.pad(gain_p, (1, 1, 1, 1), mode="replicate")
            gain_s = F.conv2d(gain_p, kernel, groups=C)[0]
            gain_full = F.interpolate(
                gain_s.unsqueeze(0), size=(H, W),
                mode="bilinear", align_corners=False,
            )[0]
            gain_hwc = gain_full.permute(1, 2, 0).contiguous()
            rgb[f] = (rgb[f] * gain_hwc).clamp(0.0, 1.0)
        out[_i0:_i1, ..., :3] = rgb.to(seg.dtype)
        _i0 = _i1
    return out


def _declick_audio_seam(audio, seam_frame, fps=24.0, milliseconds=5.0):
    """
    Remove a hard sample discontinuity at the A/B audio seam without changing
    duration or sync.

    The first B sample is shifted so its slope continues from the last two A
    samples, then that tiny correction decays to zero with a half-cosine over
    a few milliseconds. No crossfade overlap, no time stretch, no resampling.
    """
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    seam = int(round(float(seam_frame) / float(fps) * sr))

    if seam < 2 or seam >= int(waveform.shape[-1]):
        return audio

    n = int(round(float(milliseconds) * 0.001 * sr))
    n = max(2, min(n, int(waveform.shape[-1]) - seam))
    if n < 2:
        return audio

    w = waveform.clone()

    prev2 = w[..., seam - 2]
    prev1 = w[..., seam - 1]
    first_b = w[..., seam]

    # Continue A's instantaneous slope instead of forcing a zero slope.
    target_first_b = prev1 + (prev1 - prev2)
    correction = first_b - target_first_b

    k = torch.arange(n, device=w.device, dtype=w.dtype)
    decay = 0.5 * (
        1.0 + torch.cos(
            torch.tensor(math.pi, device=w.device, dtype=w.dtype)
            * k / float(n - 1)
        )
    )

    w[..., seam:seam + n] = (
        w[..., seam:seam + n]
        - correction.unsqueeze(-1) * decay
    )

    return {
        "waveform": w,
        "sample_rate": sr,
    }


def _pad_motion_context_block_to_target(block, target_video):
    """
    MiniMax H3 pads the TARGET video latent internally to the DiT patch grid
    (patch size 1x2x2), but condition latents are patchified directly.

    If an input resolution is not a multiple of 32, the VAE latent can have
    an odd H or W (e.g. 525x799 -> latent 32x49). The target is internally
    padded to 32x50, while an unpadded motion-context block would make
    patchify_video() reshape fail.

    Pad only the copied conditioning block, on the bottom/right, to the exact
    spatial grid the target will use. The sampled/output latent itself is NOT
    resized and keeps its original geometry.
    """
    if block.ndim != 5 or target_video.ndim != 5:
        raise ValueError(
            "MiniMax H3 Motion Context RAM: expected 5D video latents."
        )

    # H3 diffusion patch size is spatial 2x2.
    target_h = int(target_video.shape[3])
    target_w = int(target_video.shape[4])
    padded_h = ((target_h + 1) // 2) * 2
    padded_w = ((target_w + 1) // 2) * 2

    h = int(block.shape[3])
    w = int(block.shape[4])

    if h > padded_h or w > padded_w:
        raise RuntimeError(
            "MiniMax H3 Motion Context RAM: context block is larger than "
            f"target patch grid ({w}x{h} vs {padded_w}x{padded_h})."
        )

    pad_h = padded_h - h
    pad_w = padded_w - w

    if pad_h == 0 and pad_w == 0:
        return block

    # torch.nn.functional.pad for [B,C,T,H,W]:
    # (W_left, W_right, H_top, H_bottom)
    padded = torch.nn.functional.pad(
        block,
        (0, pad_w, 0, pad_h),
        mode="constant",
        value=0.0,
    )

    _LOG.info(
        "MiniMax H3 Motion Context RAM: padded context condition "
        "%dx%d -> %dx%d latent pixels for DiT 2x2 patch grid",
        w, h, int(padded.shape[4]), int(padded.shape[3]),
    )
    return padded



class MiniMaxH3MotionContextRAM:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "latent": ("LATENT",),
                "context_latent": ("LATENT",),
                "context_length": (
                    ["22", "5", "39", "56"],
                    # v14.178 一镜到底全球方案落地 P0-1: 默认 39→22。
                    # 官方 AddGuide 锚定=上一段尾部 22 帧; 22 帧上下文足够锚住接缝又不浪费净输出,
                    # 档位 5/22/39/56 保留可配。
                    {"default": "22"},
                ),
                "audio_context_length": (
                    "INT",
                    {
                        # v14.178 一镜到底全球方案落地 P0-1: 独立音频上下文, 默认 24 帧
                        # (比视频 22 帧多 2 帧以对齐 40Hz 音频 latent 网格: 24/24*40=40 整步)。
                        # 原 0 = 回退跟随视频档; 现独立默认 24, 保音频线连续。
                        "default": 24,
                        "min": 0,
                        "max": 240,
                        "step": 1,
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "conditioning",
        "trim_frames",
        "video_context_tokens",
        "audio_context_tokens",
        "build",
    )
    FUNCTION = "apply"
    CATEGORY = "BSAI/H3 Film Factory"

    def apply(
        self,
        conditioning,
        latent,
        context_latent,
        context_length,
        audio_context_length,
    ):
        guide_api = _ensure_patches()

        target_video, _ = _streams_from_latent(
            latent, "latent"
        )
        source_video, _ = _streams_from_latent(
            context_latent, "context_latent"
        )

        if target_video.shape[0] != source_video.shape[0]:
            raise ValueError(
                "MiniMax H3 Motion Context RAM: batch size differs between "
                "previous and next clip."
            )
        if target_video.shape[1] != source_video.shape[1]:
            raise ValueError(
                "MiniMax H3 Motion Context RAM: video latent channels differ."
            )
        if target_video.shape[3:] != source_video.shape[3:]:
            sw = int(source_video.shape[4]) * 16
            sh = int(source_video.shape[3]) * 16
            tw = int(target_video.shape[4]) * 16
            th = int(target_video.shape[3]) * 16
            # v1.25: resolution mismatch no longer aborts the render - the motion
            # context latent is spatially trilinear-resized to the target latent
            # resolution. H3 uses RoPE, so spatially interpolated motion features
            # remain valid conditioning and cross-clip continuity is preserved.
            _LOG.warning(
                "[H3 Motion Context] resolution mismatch: context %dx%d -> target %dx%d; "
                "auto-resizing motion-context latent spatially (trilinear).",
                sw, sh, tw, th,
            )
            try:
                _samples = context_latent["samples"]
                if getattr(_samples, "is_nested", False):
                    _parts = list(_samples.unbind())
                elif isinstance(_samples, (tuple, list)):
                    _parts = list(_samples)
                else:
                    raise ValueError(
                        "context_latent['samples'] is not a joint AV latent"
                    )
                _v = _parts[0]
                _v = torch.nn.functional.interpolate(
                    _v,
                    size=(
                        int(_v.shape[2]),
                        int(target_video.shape[3]),
                        int(target_video.shape[4]),
                    ),
                    mode="trilinear",
                    align_corners=False,
                )
                _parts[0] = _v
                # v1.26: 不能写回 context_latent["samples"]——context_latent 可能是
                # _LazyDiskLatent（dict 子类），其 __getitem__("samples") 恒从磁盘
                # mmap 重新加载原始段，写回被忽略（日志实锤：resize 警告后仍报
                # "context block is larger than target patch grid 120x68 vs 60x34"）。
                # 改为构造普通 LATENT dict 局部替换，让 _video_tail_from_latent /
                # _audio_tail_from_latent 读到 resize 后的视频流（音频流保持原样）。
                context_latent = {
                    "samples": (
                        comfy.nested_tensor.NestedTensor(tuple(_parts))
                        if getattr(_samples, "is_nested", False)
                        else type(_samples)(_parts)
                    )
                }
                source_video = _v
            except Exception as _re:
                raise ValueError(
                    "MiniMax H3 Motion Context RAM: resolution mismatch "
                    f"{sw}x{sh} -> {tw}x{th}. Auto-resize failed: {_re}"
                )

        context_frames = int(context_length)
        target_frame_count = _pixel_frames(
            int(target_video.shape[2])
        )

        if context_frames >= target_frame_count:
            raise ValueError(
                "MiniMax H3 Motion Context RAM: context window must be "
                "shorter than the next clip."
            )

        blocks, offsets, span = _video_tail_from_latent(
            context_latent, context_frames
        )

        # v14.178 一镜到底全球方案落地 P1-7: 段尾冻结检测 + Safe Tail Bridge。
        # Herrgotts 洞察: H3 常提前到达 last frame 并在 clip 尾部数帧"冻结"
        # (人站定、镜头不动), 直接钉尾帧会把"假结尾"传给下段做锚点 → 下段起点
        # 错位重生成。latent 域估计末尾 3 步 vs 全段平均运动能量:
        # 若尾段运动能量 < 均值 15% → 判定冻结, 丢弃最后 1 个锚点块(约 1 步 ≈
        # Safe Tail Bridge 2 帧缓冲), 让锚点停在仍在运动的帧上。窗口/trim 不变,
        # 不破坏 %5==0 帧网格。
        try:
            _vt = source_video[0]  # [C, T, H, W]
            _diffs = [
                float(torch.mean((_vt[:, k + 1] - _vt[:, k]) ** 2))
                for k in range(_vt.shape[1] - 1)
            ]
            if _diffs:
                _avg_motion = sum(_diffs) / len(_diffs)
                _tail_motion = sum(_diffs[-3:]) / 3.0
                if _avg_motion > 0 and _tail_motion < 0.15 * _avg_motion and len(blocks) > 1:
                    _LOG.warning(
                        "MiniMax H3 Motion Context RAM: 段尾冻结检测命中"
                        "(尾段运动 %.5f < 全段均值 %.5f 的 15%%), 丢弃最后 1 个锚点块作 Safe Tail Bridge。",
                        _tail_motion,
                        _avg_motion,
                    )
                    blocks = blocks[:-1]
                    offsets = offsets[:-1]
        except Exception as _fe:
            _LOG.info("frozen-tail check skipped: %s", _fe)

        keyframes = []
        _padded_blocks = []  # v14.178 P0-2: 收集对齐后的视频块用于官方成对锚点
        for pixel_index, block in zip(offsets, blocks):
            block = _pad_motion_context_block_to_target(
                block,
                target_video,
            )
            _padded_blocks.append(block)
            if guide_api == "native":
                # Same one-token block, same pixel offset, same order as v14.21.
                # New ComfyUI can express the interior anchor directly.
                keyframes.append(
                    {
                        "resolved_frame_index": int(pixel_index),
                        "latent": block,
                    }
                )
            else:
                keyframes.append(
                    {
                        # Old stock H3 only accepts first/last here. The exact
                        # temporal coordinate rides in MC_KEY and is rewritten
                        # after stock PackedLayout construction.
                        "resolved_frame_index": 0,
                        MC_KEY: int(pixel_index),
                        "latent": block,
                    }
                )

        # Carry audio from the SAME previous sampled AV latent.
        a_frames = int(audio_context_length) or span
        audio_latent, audio_t, overhang = _audio_tail_from_latent(
            context_latent, a_frames
        )

        # v14.178 一镜到底全球方案落地 P0-2: 对齐官方 minimax_keyframes schema ——
        # 追加 frame_idx=0 成对锚点 {"resolved_frame_index": 0, "latent": <上一段尾部
        # 视频 latent 拼合>, "audio_latent": <上一段尾部音频 latent>}。
        # 官方 AddGuide 语义: "上一段尾部 22 帧在本段 frame 0 同时续上视频+音频双流",
        # keyframe 每步重注入、永不进入去噪。audio_latent 直接取自已 audio_vae 编码的
        # 上一段采样 latent 尾部(40Hz 网格已经 _audio_tail_from_latent snap 对齐,
        # 32kHz stereo [B,32,2,T40]), 不再二次 VAE 重编码以免引入解码漂移。
        # 写入键名即官方 "minimax_keyframes"(下方 conditioning_set_values),
        # 旧 MC_KEY/minimax_refs 兼容路径保留作 fallback。
        try:
            if audio_latent is not None and _padded_blocks:
                keyframes.append(
                    {
                        "resolved_frame_index": 0,
                        "latent": torch.cat(_padded_blocks, dim=2),
                        "audio_latent": audio_latent,
                    }
                )
        except Exception as _pe:
            _LOG.info("official paired keyframe skipped: %s", _pe)

        # EXACT v14.21 end-alignment calculation.
        end_frame = float(span) + overhang / FRAME_RESCALE
        end_coord = round(FRAME_RESCALE * end_frame)
        end_frame = end_coord / FRAME_RESCALE

        if guide_api == "native":
            # New PackedLayout starts native guide audio at:
            # target_origin + FRAME_RESCALE * resolved_frame_index.
            # Choose the start index so its END is exactly the same position
            # as v14.21's _fixup_audio():
            # target_origin + FRAME_RESCALE * end_frame - audio_t.
            audio_start_frame = (
                float(end_frame)
                - float(audio_t) / FRAME_RESCALE
            )
            keyframes.append(
                {
                    "resolved_frame_index": float(audio_start_frame),
                    "audio_latent": audio_latent,
                }
            )
            out = node_helpers.conditioning_set_values(
                conditioning,
                {"minimax_keyframes": keyframes},
            )
        else:
            values = {
                "minimax_keyframes": keyframes,
                "minimax_frame_count": int(target_frame_count),
            }

            audio_ref = {
                "kind": "audio",
                "ref_audio_t": int(audio_t),
                "audio_latent": audio_latent,
            }
            audio_ref[MC_AUDIO_KEY] = float(end_frame)

            out = node_helpers.conditioning_set_values(
                conditioning, values
            )
            out = node_helpers.conditioning_set_values(
                out,
                {"minimax_refs": [audio_ref]},
                append=True,
            )

        _LOG.info(
            "MiniMax H3 Motion Context RAM: %d video frames -> %d latent "
            "conditioning blocks, %d audio latent steps, trim=%d",
            span, len(blocks), audio_t, span,
        )

        return (
            out,
            int(span),
            int(len(blocks)),
            int(audio_t),
            BUILD,
        )


def _temporal_gray(frame, out_h=96):
    """
    Small exposure-normalized grayscale descriptor used only to decide whether
    B should start 0, 1 or 2 decoded frames earlier.
    """
    x = frame[..., :3].detach().float().permute(2, 0, 1).unsqueeze(0).cpu()
    y = (
        x[:, 0:1] * 0.299
        + x[:, 1:2] * 0.587
        + x[:, 2:3] * 0.114
    )
    h0 = int(frame.shape[0])
    w0 = int(frame.shape[1])
    oh = min(int(out_h), h0)
    ow = max(8, int(round(float(w0) * float(oh) / max(1.0, float(h0)))))
    y = torch.nn.functional.interpolate(
        y, size=(oh, ow), mode="bilinear", align_corners=False
    )[0, 0]
    y = (y - y.mean()) / y.std(unbiased=False).clamp_min(1e-4)
    return y


def _temporal_candidate_score(decoded, previous_frames, candidate_index):
    """
    Compare a candidate first B frame with a constant-velocity prediction from
    the last three A frames. Moving regions receive extra weight, so a person
    walking toward camera matters more than the static background.

    Returns (score, jump_ratio). jump_ratio > 1 means the seam step is larger
    than the recent A motion.
    """
    seam = int(previous_frames)
    ci = int(candidate_index)
    if seam < 3 or ci < seam or ci >= int(decoded.shape[0]):
        return float("inf"), float("inf")

    a0 = _temporal_gray(decoded[seam - 3])
    a1 = _temporal_gray(decoded[seam - 2])
    a2 = _temporal_gray(decoded[seam - 1])
    c = _temporal_gray(decoded[ci])

    v0 = a1 - a0
    v1 = a2 - a1
    velocity = v1 * 0.65 + v0 * 0.35
    predicted = a2 + velocity

    motion = v1.abs() + v0.abs() * 0.5
    motion_mean = motion.mean().clamp_min(1e-5)
    weight = 0.25 + (motion / motion_mean).clamp(max=4.0)

    mse = float((((c - predicted) ** 2) * weight).mean().item())

    cross = c - a2
    expected_norm = float(velocity.norm().item())
    cross_norm = float(cross.norm().item())
    jump_ratio = cross_norm / max(expected_norm, 1e-6)

    # Penalize both a forward jump and a near-duplicate/replay.
    mag_penalty = abs(math.log(max(jump_ratio, 1e-6)))

    denom = max(
        float(velocity.norm().item()) * float(cross.norm().item()),
        1e-6,
    )
    cosine = float(
        (velocity.flatten() * cross.flatten()).sum().item() / denom
    )
    cosine = max(-1.0, min(1.0, cosine))
    direction_penalty = 1.0 - cosine

    score = mse + 0.02 * mag_penalty + 0.02 * direction_penalty
    return float(score), float(jump_ratio)


def _auto_early_seam_shift(decoded, previous_frames, warmup_frames, max_early=2):
    """
    Detect the small 'person jumps forward' seam seen after Motion Context.

    The nominal B start is unchanged unless:
      * the nominal seam step is clearly larger than recent A motion, AND
      * starting B 1 or 2 already-decoded warm-up frames earlier gives a
        meaningfully better temporal continuation.

    Returns 0, -1 or -2. Negative means B starts earlier.
    """
    warm = int(warmup_frames)
    seam = int(previous_frames)

    if warm <= 0 or seam < 3:
        return 0

    nominal = seam + warm
    max_early = min(int(max_early), warm)
    offsets = [0] + [-i for i in range(1, max_early + 1)]

    results = {}
    for off in offsets:
        idx = nominal + off
        if idx < seam or idx >= int(decoded.shape[0]):
            continue
        results[off] = _temporal_candidate_score(
            decoded, seam, idx
        )

    if 0 not in results:
        return 0

    nominal_score, nominal_jump = results[0]

    # v14.249 (S7): 接缝 jump ratio 上抛 —— 20 段长链首次获得段级接缝质量仪表。
    # 旧实现只在决定早切时打 logging.info(通常不显示), nominal_jump<=1.35 静默
    # 返回, 接缝统计永远到不了控制台。现无条件 print; >12 打熔断告警(报告实测
    # jump ratio 6.9-16 区间, >12 即用户可见跳变), 建议对该段 replace_mode 重渲。
    # 只告警不自动重渲: 避免 12h 长链中途自动重试打乱渲染计划。
    if math.isfinite(nominal_jump):
        print(
            f"[H3 Disk Join] v14.249 接缝 jump ratio={nominal_jump:.2f}"
            f" (nominal score={nominal_score:.5f})"
        )
        if nominal_jump > 12.0:
            print(
                f"[H3 Disk Join] ⚠️ v14.249 接缝 jump ratio {nominal_jump:.2f} > 12 熔断阈值:"
                f" 该段接缝跳变明显, 建议对该段 replace_mode 换 seed 重渲"
            )

    # No obvious forward jump: preserve the exact nominal 22-frame cut.
    if not math.isfinite(nominal_score) or nominal_jump <= 1.35:
        return 0

    valid = [
        (off, vals[0])
        for off, vals in results.items()
        if math.isfinite(vals[0])
    ]
    if not valid:
        return 0

    best_off, best_score = min(valid, key=lambda x: x[1])

    # Require at least a 6% score improvement before touching the seam.
    if best_off == 0 or best_score >= nominal_score * 0.94:
        return 0

    # If -1 is almost as good as -2, prefer -1: smallest possible correction.
    near_best = best_score * 1.03
    for preferred in (-1, -2):
        if preferred in results and results[preferred][0] <= near_best:
            chosen = preferred
            break
    else:
        chosen = best_off

    _LOG.info(
        "MiniMax H3 Motion Context Join: auto seam shift=%d frame(s); "
        "nominal jump ratio=%.3f, scores=%s",
        chosen,
        nominal_jump,
        {
            k: round(v[0], 5)
            for k, v in sorted(results.items())
        },
    )
    return int(chosen)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3MotionContextRAM": MiniMaxH3MotionContextRAM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3MotionContextRAM": "BSAI H3 Film Factory | Motion Context RAM",
}
