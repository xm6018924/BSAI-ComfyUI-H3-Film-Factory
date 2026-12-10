"""Weight lookup and reference media helpers for the vendored Tela tier."""

from __future__ import annotations

import math
import wave
from pathlib import Path

from PIL import Image

H3_FPS = 24
MAX_REFERENCE_IMAGES = 9
MIN_GUIDE_FRAMES = 5

ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
PIKA_REF2VA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"


def find_weight(category: str, filename: str) -> Path:
    import folder_paths

    for candidate in folder_paths.get_filename_list(category):
        if Path(candidate).name.casefold() == filename.casefold():
            return Path(folder_paths.get_full_path_or_raise(category, candidate)).resolve()
    raise FileNotFoundError(f"请在 ComfyUI 的 {category} 模型路径中加入 {filename}")


def resolve_weight(category: str, selection: str, default_filename: str) -> Path:
    import folder_paths

    if selection in ("auto", None):
        return find_weight(category, default_filename)
    return Path(folder_paths.get_full_path_or_raise(category, selection)).resolve()


def checkpoint_path(checkpoint: str) -> Path:
    import folder_paths

    return Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()


def validate_reference_inputs(mode, *, primary_picture, extra_picture_count, guide, audio):
    if mode != "Ref2VA" and (extra_picture_count or guide or audio):
        raise ValueError("额外的参考图、参考视频与参考音频只能在 Ref2VA 下使用。")
    picture_count = int(primary_picture) + extra_picture_count
    if picture_count > MAX_REFERENCE_IMAGES:
        raise ValueError(f"Ref2VA 最多接受 {MAX_REFERENCE_IMAGES} 张参考图。")
    if audio and not (picture_count or guide):
        raise ValueError("参考音频需要至少一张参考图或一段参考视频。")


def validate_guide_frames(frame_count: int) -> None:
    if frame_count < MIN_GUIDE_FRAMES:
        raise ValueError(f"Tela 参考视频至少需要 {MIN_GUIDE_FRAMES} 帧（{H3_FPS} fps）。")


def reference_frame_indices(frame_count: int, source_fps: float) -> list[int]:
    if frame_count < 1 or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Tela 参考视频需要有效帧数与正数帧率。")
    output_count = max(1, round(frame_count * H3_FPS / source_fps))
    return [min(int(index * source_fps / H3_FPS), frame_count - 1) for index in range(output_count)]


def save_reference(tensor, path: Path) -> Path | None:
    if tensor is None:
        return None
    if len(tensor) != 1:
        raise ValueError("Tela 每个参考图输入只接受一张图片。")
    frame = tensor[0].detach().cpu()
    if frame.ndim == 3 and frame.shape[-1] == 1:
        frame = frame.repeat(1, 1, 3)
    elif frame.ndim == 3 and frame.shape[-1] >= 3:
        frame = frame[..., :3]
    pixels = (frame.clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(pixels).save(path)
    return path


def reference_audio_samples(audio):
    waveform = audio["waveform"]
    if waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2) or waveform.shape[2] == 0:
        raise ValueError("Tela 需要一段非空的单声道或立体声参考音频。")
    return waveform[0].detach().cpu().transpose(0, 1).float().clamp(-1, 1).contiguous()


def save_audio_reference(audio, path: Path) -> Path:
    samples = reference_audio_samples(audio)
    pcm = (samples * 32767).round().numpy().astype("<i2").tobytes()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(samples.shape[1])
        output.setsampwidth(2)
        output.setframerate(audio["sample_rate"])
        output.writeframes(pcm)
    return path