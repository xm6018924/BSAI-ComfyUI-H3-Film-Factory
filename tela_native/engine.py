"""Tela native generation and refinement entry points (vendored).

`generate_latent` is the 1st pass (Pika 6-step LCM from an empty latent) and
`refine_latent` is the 2nd pass (Euler / TauMate refine from an upscaled latent).
Both talk to the runtime through latent_worker.py exactly like the original
plugin, they just no longer import anything from the Mie-Tela directory.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from time import sleep

import numpy as np

from . import media
from .latent_worker import PIKA_KNOTS
from .process import (
    allocate_comfy_task_directory, make_comfy_progress_callback, prepare_vram_for_subprocess,
    run_output_process, temporary_inputs,
)
from .refine_request import AUDIO_SHIFT, VIDEO_SHIFT, build_request, simple_refine_sigmas
from .runtime import (
    find_executable, find_h3_library, runtime_root, tela_subprocess_env, tokenizer_root,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoRA:
    path: Path
    strength: float
    mode: str = "branch"

    def argument(self) -> str:
        return f"{self.path}:{self.strength:g}:{self.mode}"


def _check_interrupted():
    from comfy import model_management

    model_management.throw_exception_if_processing_interrupted()


def _release_vram():
    from comfy import model_management

    # v2.230: 先挂钩子，再在 hold_worker 里腾显存 —— 窗口内 hook 不碰常驻 worker，
    # 否则 unload_all_models 内部的 free_memory(1e30) 会把马上要复用的 worker 关掉。
    try:
        from . import residency

        residency.install_memory_hook(model_management)
        with residency.hold_worker():
            prepare_vram_for_subprocess(model_management)
        return
    except Exception:  # noqa: BLE001 - 挂不上就用一次性 spawn
        logger.debug("[H3-Tela] 常驻显存钩子安装失败", exc_info=True)
    prepare_vram_for_subprocess(model_management)


def _mark_runtime_verified(executable) -> None:
    """v2.274: 真出过一次片，才给这个引擎版本打「实跑通过」标记。

    ``updater.verify_runtime()`` 只证明装得上（版本串 / ABI / 结构体），
    证明不了跑得通；自动更新清旧版必须等这里落过标记。标记写失败一律吞掉，
    绝不让一次已经成功的渲染因为记账失败而报错。
    """
    try:
        from . import updater

        updater.mark_verified(executable, note="generate/refine ok")
    except Exception as error:  # noqa: BLE001 - 记账失败不影响出片
        logger.debug("[H3-Tela] 实跑标记写入失败（忽略）: %s", error)


def generate_latent(checkpoint, prompt, geometry, seed, vram_budget, sampler, knots, loras,
                    images, reference_video=None, reference_audio=None, first=None, last=None, *,
                    preview=False, video_shift=12.0, audio_mode="generate",
                    text_encoder="auto", video_vae="auto", audio_vae="auto",
                    vae_tileshare=False, force_single_pass=False, spark=None, explicit_schedule=False,
                    audio_shift=AUDIO_SHIFT, audio_refs=(), window_settings=None,
                    strict_runtime_options=False, live_preview=None, preview_settings=None,
                    # v2.180 (2026-12-11) Tela 0.5.19 新增能力，默认 None => 不下发
                    swiglu_quant=None, plato_key=None, upscaler=None,
                    canvas=None, mask=None, canvas_denoise=None,
                    # v2.215 (2026-12-22) Tela 0.5.23+ Spectral Tracing：off|on|speed
                    spectral=None,
                    # v2.222 (2026-12-22) 稀疏注意力细调 + 资源预算（None/"" => 不下发）
                    spark_topk=None, spark_warmup=None, spark_reblock_reuse=None,
                    ram_budget=None, spill_dir=None, preload_codecs=None,
                    # v2.227 (2026-12-22) 跨段常驻：True=尝试常驻（失败自动回退一次性）
                    residency=True):
    if live_preview:
        raise NotImplementedError("工厂链路不使用 Tela 实时预览")
    executable = find_executable()
    library = find_h3_library(executable)
    tokenizer = tokenizer_root(executable)
    if not (tokenizer / "vocab.json").is_file():
        raise FileNotFoundError(f"Tela 生成需要内置 tokenizer: {tokenizer}")

    width, height, frames = geometry
    with temporary_inputs("h3-tela-input-") as work:
        references = [
            media.save_reference(image, work / f"reference-{index}.png")
            for index, image in enumerate(images, start=1)
        ]
        out = {}
        guide_audio = None
        if reference_video is not None:
            components = reference_video.get_components()
            fps = float(components.frame_rate)
            frames_rgb = components.images
            if fps != media.H3_FPS or not len(frames_rgb):
                frames_rgb = frames_rgb[media.reference_frame_indices(len(frames_rgb), fps)]
            media.validate_guide_frames(len(frames_rgb))
            guide = work / "guide.npy"
            rgb = (frames_rgb[..., :3].detach().cpu().clamp(0, 1) * 255).byte()
            np.save(guide, rgb.numpy(), allow_pickle=False)
            out.update(guide=str(guide), guide_fps=media.H3_FPS)
            guide_audio = components.audio
        for key, audio in (("guide_sound", guide_audio), ("sound", reference_audio)):
            if audio is not None:
                sound = work / f"{key}.npy"
                np.save(sound, media.reference_audio_samples(audio).numpy(), allow_pickle=False)
                out.update({key: str(sound), f"{key}_rate": audio["sample_rate"]})
        if audio_refs:
            out["audio_refs"] = []
            for index, audio in enumerate(audio_refs, start=1):
                sound = work / f"audio-reference-{index}.npy"
                np.save(sound, media.reference_audio_samples(audio).numpy(), allow_pickle=False)
                out["audio_refs"].append({"path": str(sound), "rate": audio["sample_rate"]})
        if audio_mode == "forced" and reference_audio is None and guide_audio is None:
            raise ValueError("强制沿用音频需要参考音频或带声参考视频。")

        output_dir = allocate_comfy_task_directory("h3-tela-latent-")
        output = output_dir / "tela.npz"
        progress_file = output_dir / "progress.json"

        config = work / "render.json"
        first_frame = media.save_reference(first, work / "first.png")
        last_frame = media.save_reference(last, work / "last.png")
        config.write_text(json.dumps({
            "library": str(library),
            "tokenizer": str(tokenizer),
            "checkpoint": str(media.checkpoint_path(checkpoint)),
            "text_encoder": str(media.resolve_weight("text_encoders", text_encoder, media.ENCODER)),
            "video_vae": str(media.resolve_weight("vae", video_vae, media.VIDEO_VAE)),
            "audio_vae": str(media.resolve_weight("vae", audio_vae, media.AUDIO_VAE)),
            "sampler": sampler, "knots": knots, "explicit_schedule": explicit_schedule,
            "loras": [lora.argument() for lora in loras],
            "shift": f"{video_shift:g}/{audio_shift:g}", "audio_mode": audio_mode,
            "first_frame": first_frame.name if first_frame else None,
            "last_frame": last_frame.name if last_frame else None,
            "references": [str(path) for path in references],
            "prompt": prompt, "width": width, "height": height, "frames": frames,
            "seed": seed, "vram_budget": vram_budget, "preview": preview,
            "vae_tileshare": vae_tileshare,
            "force_single_pass": force_single_pass,
            "window_settings": window_settings,
            "strict_runtime_options": strict_runtime_options,
            "spark": spark,
            "progress_file": str(progress_file),
            # v2.180: 0.5.19 直通项（空字符串/None 时 latent_worker 不下发）
            "swiglu_quant": swiglu_quant or "",
            "plato_key": str(plato_key) if plato_key else "",
            "upscaler": upscaler or "",
            "canvas": str(canvas) if canvas else "",
            "mask": str(mask) if mask else "",
            "canvas_denoise": canvas_denoise,
            # v2.215: 0.5.23+ Spectral Tracing（空字符串 => latent_worker 不下发）
            "spectral": spectral or "",
            # v2.222: 稀疏注意力细调 + 资源预算（空字符串/None => 不下发）
            "spark_topk": "" if spark_topk is None else str(spark_topk),
            "spark_warmup": "" if spark_warmup is None else str(spark_warmup),
            "spark_reblock_reuse": "" if spark_reblock_reuse is None else str(spark_reblock_reuse),
            "ram_budget": "" if ram_budget is None else str(ram_budget),
            "spill_dir": "" if spill_dir is None else str(spill_dir),
            "preload_codecs": "" if preload_codecs is None else str(preload_codecs),
            **out,
        }), encoding="utf-8")

        worker = Path(__file__).resolve().with_name("latent_worker.py")
        _release_vram()
        try:
            description = "原生 H3 latent"
            env = tela_subprocess_env(executable, library=library)
            progress_cb = make_comfy_progress_callback(False)
            used_resident = False
            if residency:
                # v2.227: 同参数的段直接复用常驻引擎，省掉 33~105 s 的权重加载。
                try:
                    from . import residency as residency_module

                    used_resident = residency_module.try_render(
                        config, output, _check_interrupted, description,
                        env=env, cwd=work,
                        key=(str(library), library.stat().st_mtime_ns),
                        progress_file=progress_file, on_progress=progress_cb,
                    )
                except Exception as error:  # noqa: BLE001 - 常驻失败一律回退一次性
                    logger.warning("[H3-Tela] 常驻渲染失败，回退一次性 spawn：%s", error)
                    used_resident = False
            if not used_resident:
                run_output_process(
                    [sys.executable, str(worker), str(config), str(output)],
                    output, _check_interrupted, description,
                    progress_file=progress_file, on_progress=progress_cb,
                    env=env, cwd=work,
                )
            import torch

            with np.load(output, allow_pickle=False) as data:
                latent = {"samples": torch.from_numpy(data["latent"]).unsqueeze(0)}
                audio = {
                    "waveform": torch.from_numpy(data["audio"]).transpose(0, 1).unsqueeze(0).contiguous(),
                    "sample_rate": int(data["audio_rate"]),
                }
                preview_frames = torch.from_numpy(data["frames"]).float().div_(255) if preview else None
            _mark_runtime_verified(executable)
            return latent, audio, preview_frames
        finally:
            output.unlink(missing_ok=True)
            progress_file.unlink(missing_ok=True)


def refine_latent(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                  video_shift=VIDEO_SHIFT, *, spark=None, audio_shift=AUDIO_SHIFT,
                  swiglu_quant=None, plato_key=None, upscaler=None, spectral=None,
                  # v2.222 (2026-12-22) 稀疏注意力细调 + 资源预算；None/"" => 不传
                  spark_topk=None, spark_warmup=None, spark_reblock_reuse=None,
                  ram_budget=None, spill_dir=None, preload_codecs=None,
                  # v2.231: H3 专用 —— refiner 常驻 host RAM 换取更多 DiT 权重常驻块
                  refiner_residency=None,
                  # v2.228: True=二采也走常驻（失败自动回退 CLI）
                  residency=True,
                  **_unused):
    import torch
    from safetensors.torch import load_file, save_file

    executable = find_executable()
    checkpoint_path = media.checkpoint_path(checkpoint)
    work = allocate_comfy_task_directory("h3-tela-refine-")
    request_path = work / "request.safetensors"
    output = work / "refined.safetensors"
    command = [
        str(executable), "render", "--request", request_path.name, "-o", output.name,
        "--checkpoint", str(checkpoint_path), "--audio", "none", "--preview", "off",
        "--vram-budget", vram_budget, "--lora", "none",
    ]
    if spark is not None:
        command.extend(("--spark", spark))
    # v2.180: 0.5.19 的 CLI 级开关；None/空 => 不传，保持旧命令行
    if swiglu_quant:
        command.extend(("--swiglu-quant", str(swiglu_quant)))
    if plato_key:
        command.extend(("--plato-key", str(plato_key)))
    if upscaler:
        command.extend(("--upscaler", str(upscaler)))
    # v2.215: Spectral Tracing（0.5.23+）。CLI 侧显式传 off 也是有意义的：
    # 引擎默认 off，但用户可能在 cfg 里选 speed。
    if spectral:
        command.extend(("--spectral", str(spectral)))
    # v2.222 (2026-12-22): 稀疏注意力细调 + 资源预算，与一采 C API 侧同名同义
    for _flag, _value in (
        ("--spark-topk", spark_topk),
        ("--spark-warmup", spark_warmup),
        ("--spark-reblock-reuse", spark_reblock_reuse),
        ("--ram-budget", ram_budget),
        ("--spill-dir", spill_dir),
        ("--preload-codecs", preload_codecs),
        ("--refiner-residency", refiner_residency),
    ):
        if _value is not None and str(_value) != "":
            command.extend((_flag, str(_value)))
    for lora in loras:
        command.extend(("--lora", lora.argument()))

    # v2.228: 二采也走常驻。C API 的 Inputs.request 等价 CLI 的 --request，
    # options 与上面的命令行同义；同一 worker 内一采<->二采 只花 0.1 s 重配。
    replay_options = [
        f"checkpoint={checkpoint_path}", "audio=none", "preview=off",
        f"vram-budget={vram_budget}", "lora=none",
        # v2.231 (2026-12-22): 必须与 CLI 同口径。CLI 在 rows>32k 时自动开 qkv_chunk
        # 分块 attention，294 帧 / 1.99MP 实测为 qkv_chunk=ON(4096) ->
        # resident=50/50 全常驻。h3_set 里不给本项时引擎按未分块处理，activation
        # 整块驻留把 26/50 个 DiT 权重块挤成流式，连带 cuda_graph 被关
        # (真机实测 resident=24/50、DiT 855 s vs CLI 同几何 719 s)。
        "qkv-chunk=auto",
    ]
    if spark is not None:
        replay_options.append(f"spark={spark}")
    if swiglu_quant:
        replay_options.append(f"swiglu-quant={swiglu_quant}")
    if plato_key:
        replay_options.append(f"plato-key={plato_key}")
    if upscaler:
        replay_options.append(f"upscaler={upscaler}")
    if spectral:
        replay_options.append(f"spectral={spectral}")
    for _flag, _value in (
        ("spark-topk", spark_topk),
        ("spark-warmup", spark_warmup),
        ("spark-reblock-reuse", spark_reblock_reuse),
        ("ram-budget", ram_budget),
        ("spill-dir", spill_dir),
        ("preload-codecs", preload_codecs),
        ("refiner-residency", refiner_residency),
    ):
        if _value is not None and str(_value) != "":
            replay_options.append(f"{_flag}={_value}")
    replay_options.extend(f"lora={lora.argument()}" for lora in loras)

    library = find_h3_library(executable)
    replay_config = work / "replay.json"
    replay_config.write_text(json.dumps({
        "library": str(library),
        "request": str(request_path),
        "options": replay_options,
        "latent_shape": [int(size) for size in tuple(video.shape)[1:]],
    }), encoding="utf-8")

    try:
        save_file(build_request(video, audio, positive, sigmas, seed, sampler, video_shift, audio_shift=audio_shift),
                  request_path)
        _release_vram()
        description = " H3 精修 latent"
        used_resident = False
        if residency:
            try:
                from . import residency as residency_module

                used_resident = residency_module.try_render(
                    replay_config, output, _check_interrupted, description,
                    env=tela_subprocess_env(executable, library=library), cwd=work,
                    key=(str(library), library.stat().st_mtime_ns),
                )
            except Exception as error:  # noqa: BLE001 - 常驻失败回退 CLI
                logger.warning("[H3-Tela] 二采常驻失败，回退 CLI：%s", error)
                used_resident = False
        if not used_resident:
            run_output_process(command, output, _check_interrupted,
                               description, env=tela_subprocess_env(executable), cwd=work)
        refined = load_file(output)["video"].unsqueeze(0)
        if refined.shape != video.shape:
            shape = tuple(refined.shape)
            del refined
            raise RuntimeError(f"Tela 返回的 latent 形状 {shape} 与期望 {tuple(video.shape)} 不一致。")
        if sys.platform == "win32":
            refined = refined.clone()
        _mark_runtime_verified(executable)
        return {"samples": refined.to(video.dtype)}
    finally:
        for path in (request_path, replay_config, output):
            for delay in (0.05, 0.1, 0.2, None):
                try:
                    path.unlink(missing_ok=True)
                    break
                except OSError as error:
                    if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                        logger.warning("无法删除 Tela 精修临时文件 %s: %s", path, error)
                        break
                    sleep(delay)