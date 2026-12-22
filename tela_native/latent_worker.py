"""Run Tela's H3 ABI in a separate process and transfer its native video latent."""

from contextlib import nullcontext
from base64 import b64encode
import ctypes as c
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic


RGB = c.POINTER(c.c_uint8)
PCM = c.POINTER(c.c_float)
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
# v0.5.19 直通项：(config 键, Tela 选项名)。值为空即不下发。
ADVANCED_OPTIONS = (
    ("swiglu_quant", "swiglu-quant"),
    ("plato_key", "plato-key"),
    ("upscaler", "upscaler"),
    ("canvas", "canvas"),
    ("mask", "mask"),
    # v2.215 (2026-12-22): Tela 0.5.23+ Spectral Tracing（前几步跑 0.65x 潜空间 + DCT 提到全分辨率）。
    # 值为 off|on|speed，空字符串=不下发（退回 0.5.22 的选项集）。
    ("spectral", "spectral"),
    # v2.222 (2026-12-22): 稀疏注意力细调 + 资源预算直通项。
    # 官方 CLI 是 `--spark-topk 0.15` 形式，C API 侧统一写成 `spark-topk=0.15`（与 vram-budget 同构）。
    # 空值不下发 => 选项集与 v2.221 完全一致。
    ("spark_topk", "spark-topk"),
    ("spark_warmup", "spark-warmup"),
    ("spark_reblock_reuse", "spark-reblock-reuse"),
    ("ram_budget", "ram-budget"),
    ("spill_dir", "spill-dir"),
    ("preload_codecs", "preload-codecs"),
    # v2.231 (2026-12-22): H3 专用显存调度 —— refiner 常驻 host RAM(约 1.5 GiB 系统内存)，
    # 把省下的显存让给 DiT 权重常驻块。二采 1.99MP 时 activation 挤占导致
    # resident 24/50 + cuda_graph 关闭(实测 285 s/步 vs 理论 132 s/步)，本项用于抬高驻留比。
    # 值 auto|host，空字符串=不下发。
    ("refiner_residency", "refiner-residency"),
)
SUPPORTED_H3_ABIS = (2, 4, 5)
PREVIEW_DEFAULTS = {"interval": 1.0, "size": 256, "frames": 1, "fps": 12, "decoder": "Latent2RGB"}
TAEH3_NAME = "taeh3.safetensors"
UPGRADE_TELA_HINT = "Open Tela Check Runtime and click Update Tela to install an approved runtime."


class NativeLibrary:
    """Tela 0.5.20 起把 C API 前缀从 h3_ 改成 tela_，这里两种都认。

    代码里所有绑定都写成 library.h3_xxx(...)，代理在 h3_ 找不到时自动回退到 tela_。
    真实符号表里若只有 tela_ 前缀（v0.5.20+），h3_ 访问会被翻译；否则保持原样。
    """

    def __init__(self, path):
        self._lib = c.CDLL(str(path))
        self._prefix = "h3_" if hasattr(self._lib, "h3_abi_version") else "tela_"

    def __getattr__(self, name):
        if name.startswith("h3_"):
            try:
                return getattr(self._lib, self._prefix + name[3:])
            except AttributeError:
                raise AttributeError(f"Tela 库缺少符号 {name}") from None
        return getattr(self._lib, name)

    @property
    def symbol_prefix(self):
        return self._prefix


def load_library(path):
    return NativeLibrary(Path(path).resolve())


class Picture(c.Structure):
    _fields_ = [
        ("rgb", RGB), ("width", c.c_int), ("height", c.c_int),
        ("megapixels", c.c_double),
    ]


class Inputs(c.Structure):
    _fields_ = [
        ("guide", RGB), ("guide_frames", c.c_int), ("guide_width", c.c_int),
        ("guide_height", c.c_int), ("guide_fps", c.c_float),
        ("sheet", RGB), ("sheet_width", c.c_int), ("sheet_height", c.c_int),
        ("prompt", c.c_char_p), ("audio", PCM), ("audio_samples", c.c_int),
        ("audio_rate", c.c_int), ("audio_channels", c.c_int),
        ("width", c.c_int), ("height", c.c_int), ("frames", c.c_int),
        ("seed", c.c_uint64), ("request", c.c_char_p),
        ("sheets", c.POINTER(Picture)), ("sheet_count", c.c_int),
        ("prompt_neg", c.c_char_p), ("cfg_scale", c.c_float),
    ]


class GuideVideo(c.Structure):
    _fields_ = [
        ("rgb", RGB), ("frames", c.c_int), ("width", c.c_int), ("height", c.c_int),
        ("fps", c.c_float), ("megapixels", c.c_double), ("audio", PCM),
        ("audio_samples", c.c_int), ("audio_rate", c.c_int), ("audio_channels", c.c_int),
    ]


class InputsV4(Inputs):
    _fields_ = [("guides", c.POINTER(GuideVideo)), ("guide_count", c.c_int)]


class PictureV5(Picture):
    _fields_ = [("window_mask", c.c_uint64)]


class GuideVideoV5(GuideVideo):
    _fields_ = [("window_mask", c.c_uint64)]


class AudioRef(c.Structure):
    _fields_ = [("pcm", PCM), ("samples", c.c_int), ("rate", c.c_int), ("channels", c.c_int)]


class InputsV5(c.Structure):
    _fields_ = [(name, c.POINTER(PictureV5) if name == "sheets" else field)
                for name, field in Inputs._fields_] + [
        ("guides", c.POINTER(GuideVideoV5)), ("guide_count", c.c_int),
        ("audio_refs", c.POINTER(AudioRef)), ("audio_ref_count", c.c_int),
    ]


class OutputSpec(c.Structure):
    _fields_ = [
        ("fps", c.c_float), ("latent_c", c.c_int), ("latent_t", c.c_int),
        ("latent_h", c.c_int), ("latent_w", c.c_int), ("family", c.c_char_p),
    ]


class Outputs(c.Structure):
    _fields_ = [
        ("frames", RGB), ("frame_count", c.c_int), ("width", c.c_int),
        ("height", c.c_int), ("audio", PCM), ("audio_samples", c.c_int),
        ("audio_rate", c.c_int), ("latent", PCM), ("latent_floats", c.c_size_t),
        ("is_cache_hit", c.c_int), ("encode_ms", c.c_double), ("pack_ms", c.c_double),
        ("sample_ms", c.c_double), ("decode_ms", c.c_double), ("restore_ms", c.c_double),
        ("step_ms", c.POINTER(c.c_double)), ("steps", c.c_int), ("peak_bytes", c.c_size_t),
    ]


class ProgressPrefix(c.Structure):
    _fields_ = [
        ("stage", c.c_int), ("step", c.c_int), ("steps", c.c_int),
        ("block", c.c_int), ("blocks", c.c_int),
    ]


class ProgressEvent(ProgressPrefix):
    _fields_ = [
        ("frames", c.c_int), ("width", c.c_int), ("height", c.c_int),
        ("video_t", c.c_int), ("video_h", c.c_int), ("video_w", c.c_int),
        ("packed_rows", c.c_int), ("resident_blocks", c.c_int), ("total_blocks", c.c_int),
        ("is_spark", c.c_int), ("spark_topk", c.c_float), ("cc", c.c_int),
        ("gpu_name", c.c_char_p), ("quant", c.c_char_p),
        ("vram_budget", c.c_size_t), ("stream_bytes", c.c_size_t),
        ("stage_ms", c.c_double), ("encode_ms", c.c_double), ("dit_ms", c.c_double), ("decode_ms", c.c_double),
        ("denoised", PCM), ("is_device", c.c_int), ("cuda_stream", c.c_void_p), ("label", c.c_char_p),
        ("decoded_rgb", RGB), ("decoded_w", c.c_int), ("decoded_h", c.c_int), ("latent_channels", c.c_int),
        ("step_tflops", c.c_double),
    ]


PROGRESS_FN = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(ProgressPrefix))


def open_preview_cuda(library_path: Path):
    names = ("cudart64_13.dll", "cudart64_12.dll") if os.name == "nt" else ("libcudart.so.13", "libcudart.so.12")
    bundled = (library_path.with_name(name) for name in names)
    runtime = next((str(path) for path in bundled if path.is_file()), names[-1])
    cuda = c.CDLL(runtime)
    cuda.cudaMemcpy2DAsync.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t,
                                      c.c_size_t, c.c_size_t, c.c_int, c.c_void_p]
    cuda.cudaMemcpy2DAsync.restype = c.c_int
    cuda.cudaStreamSynchronize.argtypes = [c.c_void_p]
    cuda.cudaStreamSynchronize.restype = c.c_int
    return cuda


def copy_preview_latent(event, cuda=None, indices=None):
    import numpy as np

    t, h, w = event.video_t, event.video_h, event.video_w
    if not event.denoised or min(t, h, w) <= 0 or max(t, h, w) > 4096 or event.latent_channels not in (0, 24):
        raise ValueError("Tela returned an invalid H3 preview latent.")
    single = indices is None
    indices = [t // 2] if single else indices
    if not event.is_device:
        source = np.ctypeslib.as_array(event.denoised, shape=(24 * t * h * w,)).reshape(24, t, h, w)
        planes = np.stack([source[:, index] for index in indices])
    else:
        if cuda is None:
            raise RuntimeError("CUDA runtime is unavailable for Tela GPU previews.")
        planes = np.empty((len(indices), 24, h, w), dtype=np.float32)
        plane_bytes = h * w * planes.itemsize
        source = c.cast(event.denoised, c.c_void_p).value
        for frame, index in zip(planes, indices):
            error = cuda.cudaMemcpy2DAsync(frame.ctypes.data, plane_bytes, source + index * plane_bytes,
                                           t * plane_bytes, plane_bytes, 24, 2, event.cuda_stream)
            if error:
                break
        # Wait for any queued copies before the callback releases its borrowed CUDA pointer.
        sync_error = cuda.cudaStreamSynchronize(event.cuda_stream)
        if error or sync_error:
            raise RuntimeError(f"CUDA could not copy the Tela preview latent (error {error or sync_error}).")
    return planes[0] if single else planes


def encode_preview(images, fps=12):
    buffer = BytesIO()
    if len(images) == 1:
        images[0].save(buffer, format="JPEG", quality=80)
    else:
        images[0].save(buffer, format="WEBP", save_all=True, append_images=images[1:],
                       duration=round(1000 / fps), loop=0, quality=80, method=0)
    return b64encode(buffer.getvalue()).decode("ascii")


class LivePreview:
    def __init__(self, settings, library_path: Path):
        import numpy as np

        self.library_path = library_path
        self.path = Path(settings["path"])
        self.staging = self.path.with_suffix(".tmp")
        self.factors = np.asarray(settings["factors"], dtype=np.float32)
        self.bias = np.asarray(settings["bias"], dtype=np.float32)
        self.interval = settings.get("interval", PREVIEW_DEFAULTS["interval"])
        self.size = settings.get("size", PREVIEW_DEFAULTS["size"])
        self.frames = settings.get("frames", PREVIEW_DEFAULTS["frames"])
        self.fps = settings.get("fps", PREVIEW_DEFAULTS["fps"])
        self.tiny_vae = settings.get("tiny_vae", False)
        self.next_frame = 0
        self.sequence = 0
        self.cuda = None
        self.gpu_failed = False
        self.warned = False

    def submit(self, event, progress):
        import numpy as np
        now = monotonic()
        if now < self.next_frame or (event.is_device and self.gpu_failed):
            return
        self.next_frame = now + self.interval
        try:
            if event.is_device and self.cuda is None:
                self.cuda = open_preview_cuda(self.library_path)
            center = event.video_t // 2
            count = min(self.frames, event.video_t)
            indices = [center]
            if count > 1:
                indices.extend(range(min(7, event.video_t)) if self.tiny_vae else
                               np.linspace(0, event.video_t - 1, count).round().astype(int).tolist())
            unique_indices = list(dict.fromkeys(indices))
            planes = dict(zip(unique_indices, copy_preview_latent(event, self.cuda, unique_indices)))
        except (OSError, ValueError, RuntimeError) as error:
            self.gpu_failed = bool(event.is_device)
            self.warn(error)
            return
        try:
            value, total = progress
            packet = {"sequence": self.sequence + 1, "value": value, "max": total,
                      "jpeg": encode_preview([self.rgb_image(planes[center])])}
            if self.tiny_vae:
                latent = np.asarray([planes[index] for index in (indices[1:] or indices)], dtype="<f2")
                packet["latent"] = {"shape": latent.shape, "data": b64encode(latent.tobytes()).decode("ascii")}
            elif count > 1:
                try:
                    packet["webp"] = encode_preview([self.rgb_image(planes[index]) for index in indices[1:]], self.fps)
                except (OSError, ValueError) as error:
                    self.warn(error)
            self.staging.write_text(json.dumps(packet), encoding="ascii")
            self.staging.replace(self.path)
            if self.sequence == 0:
                source = "GPU" if event.is_device else "CPU"
                print(f"[tela:perf] STEP_X0 preview source={source} preview=off", file=sys.stderr, flush=True)
            self.sequence += 1
        except (OSError, ValueError) as error:
            self.warn(error)

    def rgb_image(self, planes):
        import numpy as np
        from PIL import Image

        rgb = planes.transpose(1, 2, 0) @ self.factors + self.bias
        image = Image.fromarray(np.uint8(np.clip(rgb * 127.5 + 127.5, 0, 255)))
        scale = self.size / max(image.size)
        return image.resize(tuple(max(1, round(length * scale)) for length in image.size), Image.Resampling.BILINEAR)

    def warn(self, error):
        if not self.warned:
            print(f"[tela:perf:warn] Tela live preview: {error}", file=sys.stderr, flush=True)
            self.warned = True


def progress_units(stage: int, step: int, steps: int, block: int, blocks: int, fallback_steps: int) -> tuple[int, int]:
    total_steps = max(1, steps or fallback_steps)
    total = total_steps * 10 + 2
    if stage <= 0:
        return 0, total
    if stage in (1, 2):
        return 1, total
    if stage == 3:
        frac = min(1.0, max(0.0, block / max(1, blocks)))
        return min(total - 1, 1 + int((max(0, step) + frac) * 10)), total
    if stage == 4:
        return min(total - 1, 1 + (max(0, step) + 1) * 10), total
    if stage == 5:
        return total - 1, total
    if stage in (6, 7):
        return total, total
    return 0, total


class RenderProgress:
    def __init__(self, steps: int, log_path: Path, abi: int = 2):
        self.steps = steps
        self.log_path = log_path
        self.abi = abi
        self.windowed = False

    def update(self, stage: int, step: int, steps: int, block: int, blocks: int) -> tuple[int, int] | None:
        if self.abi >= 4:
            if stage == 2:
                self.windowed = steps > self.steps
                self.steps = steps or self.steps
        elif stage == 2:  # ABI 2 logs the plan before emitting SAMPLE_START.
            self.steps = steps or self.steps
            try:
                with self.log_path.open(encoding="utf-8", errors="replace") as log:
                    for line in log:
                        if not line.startswith("context_window "):
                            continue
                        plan = re.search(r"\bwindows=(\d+)\b.*\bblend=(pin|average)\b", line)
                        if plan:
                            self.windowed = int(plan[1]) > 1
                            if plan[2] == "pin":
                                self.steps *= int(plan[1])
                        break
            except OSError:
                pass
        elif stage == 4 and steps > self.steps:
            self.windowed = True
            self.steps = steps

        if stage == 3 and self.windowed:
            return None

        # Before SAMPLE_START the total is tentative. Keep its progress at zero.
        return progress_units(stage if stage >= 2 else 0, step, self.steps, block, blocks, self.steps)


def video_shape(width, height, frames, latent_floats):
    if width < 32 or height < 32 or width % 32 or height % 32 or frames < 5 or (frames - 5) % 17:
        raise RuntimeError(f"Tela returned invalid video latent dimensions: {width}x{height}, {frames} frames")
    shape = (24, ((frames - 5) // 17) * 5 + 2, height // 16, width // 16)
    if shape[0] * shape[1] * shape[2] * shape[3] != latent_floats:
        raise RuntimeError(f"Tela returned {latent_floats} floats for video latent {shape}")
    return shape


def pika_options(job, abi=2):
    loras = [f"{job['lora']}:1.0:branch"]
    loras.extend(f"{item['path']}:{item['strength']:g}:{item['mode']}" for item in job.get("extra_loras", ()))
    return generation_options(dict(job, sampler="lcm", knots=PIKA_KNOTS, loras=loras), abi)


def generation_window_options(job, abi):
    if job.get("force_single_pass"):
        return [f"window-frames={job['frames']}"]
    settings = job.get("window_settings") or {}
    blend = settings.get("window_blend", "auto")
    if abi < 4 and blend not in ("auto", "pin", "average"):
        raise ValueError(f"Warmup and custom carry frames require Tela v0.5.1 or newer. {UPGRADE_TELA_HINT}")
    defaults = {"window_frames": 0, "window_overlap": 0, "window_blend": "auto", "window_rope": "local"}
    return [f"{key.replace('_', '-')}={settings[key]}" for key, default in defaults.items()
            if settings.get(key, default) != default]


def generation_options(job, abi=2):
    if job["sampler"] == "res_multistep" and abi < 5:
        raise ValueError(f"res_multistep requires Tela v0.5.8 (H3 ABI 5). {UPGRADE_TELA_HINT}")
    if job.get("strict_runtime_options"):
        if job.get("live_preview") and abi < 4:
            raise ValueError(f"Live Preview requires Tela v0.5.1 (H3 ABI 4) or newer. {UPGRADE_TELA_HINT}")
        if job.get("vae_tileshare") and abi != 2:
            raise ValueError("INT8 TileShare requires Tela v0.4.8 (H3 ABI 2). Turn off INT8 TileShare, "
                             "or use Restore Previous Version in Tela Check Runtime if v0.4.8 is installed "
                             "as the previous runtime.")
    knots = job["knots"]
    options = [
        f"checkpoint={job['checkpoint']}", f"text-encoder={job['text_encoder']}",
        f"video-vae={job['video_vae']}", f"video-vae-decode={job['video_vae']}",
        f"audio-vae={job['audio_vae']}", f"tokenizer={job['tokenizer']}",
        f"vram-budget={job['vram_budget']}", f"sampler={job['sampler']}",
    ]
    # In ABI 4, a positive steps option clears explicit knots during engine configuration.
    if not job.get("explicit_schedule"):
        options.append(f"steps={len(knots.split(',')) - 1}")
    options.extend((
        f"knots={knots}", f"shift={job.get('shift', '12/3')}", f"audio={job.get('audio_mode', 'generate')}",
        "preview=off", "lora=none",
    ))
    if job.get("vae_tileshare"):
        if abi == 2:
            options.append("quant=vae-video-dec=int8:tile")
        else:
            # The quant option also assigns a preset filename. The explicit selection must win.
            options.insert(0, "quant=vae-video-dec=int8")
            print(f"[tela:perf:warn] VAE TileShare is unavailable in ABI {abi}. Using the standard INT8 decoder.",
                  file=sys.stderr, flush=True)
    options.extend(generation_window_options(job, abi))
    if job.get("spark") is not None:
        options.append(f"spark={job['spark']}")
    # v2.180 (2026-12-11): Tela 0.5.19 新增能力的直通开关。
    # 只在被显式设置时下发；默认全空 => 与 0.5.18 的选项集完全一致。
    for job_key, flag in ADVANCED_OPTIONS:
        value = job.get(job_key)
        if value not in (None, ""):
            options.append(f"{flag}={value}")
    if job.get("canvas_denoise") is not None and str(job.get("canvas") or ""):
        options.append(f"denoise={float(job['canvas_denoise']):g}")
    for key in ("first_frame", "last_frame"):
        if job.get(key):
            options.append(f"{key.replace('_', '-')}={job[key]}")
    options.extend(f"lora={spec}" for spec in job["loras"])
    return options


WINDOWS_PATH_OPTIONS = {
    "checkpoint", "text-encoder", "video-vae", "video-vae-decode", "audio-vae",
    "tokenizer", "first-frame", "last-frame", "lora",
    # v2.180: 0.5.19 的三个路径型选项，同样走 ANSI 编码保护
    "plato-key", "canvas", "mask",
}


def encode_native_option(option: str, path_encoding: str = "mbcs") -> bytes:
    key, _, value = option.partition("=")
    if os.name != "nt" or key not in WINDOWS_PATH_OPTIONS:
        return option.encode("utf-8")

    if path_encoding == "utf-8":
        # v0.5.20 (tela_* 符号) 起，DLL 的窄字符串按 UTF-8 解析；再按 ANSI 编码会被它拒收
        # （"No mapping for the Unicode character exists in the target multi-byte code page"）。
        return key.encode("ascii") + b"=" + value.encode("utf-8")

    # v0.5.19 及更早（h3_* 符号）：Tela 用 ANSI 窄字符串构造 Windows 路径。
    try:
        encoded = value.encode("mbcs")
        if encoded.decode("mbcs") == value:
            return key.encode("ascii") + b"=" + encoded
    except UnicodeError:
        pass
    raise ValueError(f"Tela's Windows DLL cannot represent the {key} path in the current ANSI code page: {value}")


def native_error(message: bytes) -> str:
    try:
        return message.decode("utf-8")
    except UnicodeDecodeError:
        return message.decode("mbcs" if os.name == "nt" else "utf-8", errors="replace")


def library_abi(library):
    library.h3_abi_version.restype = c.c_uint32
    return library.h3_abi_version()


def bind(library):
    abi = library_abi(library)
    if abi not in SUPPORTED_H3_ABIS:
        raise RuntimeError(f"Unsupported Tela H3 ABI {abi}. Supported H3 ABIs: 2, 4 and 5.")
    input_type = {2: Inputs, 4: InputsV4, 5: InputsV5}[abi]
    structures = [("h3_picture_bytes", PictureV5 if abi == 5 else Picture),
                  ("h3_inputs_bytes", input_type), ("h3_outputs_bytes", Outputs)]
    if abi >= 4:
        structures += [("h3_video_bytes", GuideVideoV5 if abi == 5 else GuideVideo),
                       ("h3_output_spec_bytes", OutputSpec)]
        library.h3_get_output_spec.argtypes = [c.c_void_p, c.POINTER(OutputSpec)]
        library.h3_get_output_spec.restype = c.c_int
    if abi == 5:
        structures.append(("h3_audio_ref_bytes", AudioRef))
    for name, structure in structures:
        measure = getattr(library, name)
        measure.restype = c.c_size_t
        if measure() != c.sizeof(structure):
            raise RuntimeError(f"Tela ABI size mismatch for {structure.__name__}.")
    library.h3_open.argtypes = [c.POINTER(c.c_char_p), c.c_int]
    library.h3_open.restype = c.c_void_p
    library.h3_error.argtypes = [c.c_void_p]
    library.h3_error.restype = c.c_char_p
    library.h3_render.argtypes = [c.c_void_p, c.POINTER(input_type), c.POINTER(Outputs)]
    library.h3_render.restype = c.c_int
    library.h3_set_progress.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
    library.h3_set_progress.restype = None
    library.h3_close.argtypes = [c.c_void_p]
    library.h3_close.restype = None
    # v2.227 (2026-12-22): 常驻会话需要的两个符号。0.5.20+ 导出为 tela_ 前缀，
    # NativeLibrary 代理会自动回退；旧运行时没有这两个符号时保持一次性语义。
    try:
        library.h3_free_vram.argtypes = [c.c_void_p]
        library.h3_free_vram.restype = c.c_int
        library.h3_set.argtypes = [c.c_void_p, c.POINTER(c.c_char_p), c.c_int]
        library.h3_set.restype = c.c_int
    except AttributeError:
        pass
    return abi, input_type


def supports_residency(library) -> bool:
    """运行时是否具备常驻所需符号（h3_free_vram / h3_set）。"""
    return hasattr(library, "h3_free_vram") and hasattr(library, "h3_set")


def dll_search_path(path):
    return os.add_dll_directory(str(path.parent)) if os.name == "nt" else nullcontext()


class EngineSession:
    """常驻引擎会话（v2.227）。

    与一次性 render 的差别：library / engine 跨多次 render 复用。
      load()       首次加载 dll + bind；同一 dll 后续直接返回
      configure()  options 不变 => 复用（零成本）；变了 => h3_set "reset"+options 重配
      free_vram()  h3_free_vram —— 让出显存但保留引擎（park）
      close()      h3_close + 卸载 dll 搜索目录

    实测依据：本机 11 GiB INT4 权重 + 13.9 GiB 编码器首次加载约 33.4 s，
    复用后每段只剩 DiT + 解码。多段任务的加速就来自这里。
    """

    def __init__(self):
        self.library = None
        self.engine = None
        self.options = None
        self.path = None
        self.abi = None
        self.input_type = None
        self._search = None

    def load(self, path):
        if self.library is None:
            self._search = dll_search_path(path)
            self._search.__enter__()
            self.library = load_library(path)
            self.abi, self.input_type = bind(self.library)
            self.path = str(path)
        elif str(path) != self.path:
            raise RuntimeError(
                f"常驻 worker 内 Tela 库发生切换（{self.path} -> {path}），已中止本次渲染。")
        return self.library, self.abi, self.input_type

    def configure(self, options, path_encoding):
        encoded = [encode_native_option(option, path_encoding) for option in options]
        if self.engine is None:
            argv = (c.c_char_p * len(encoded))(*encoded)
            self.engine = self.library.h3_open(argv, len(encoded))
            if not self.engine:
                raise RuntimeError(native_error(self.library.h3_error(None)))
            print(f"tela_worker engine=open pid={os.getpid()}", file=sys.stderr, flush=True)
        elif list(options) != self.options:
            argv = (c.c_char_p * (len(encoded) + 1))(b"reset", *encoded)
            if self.library.h3_set(self.engine, argv, len(encoded) + 1):
                error = native_error(self.library.h3_error(self.engine))
                self.close_engine()
                raise RuntimeError(error)
            print(f"tela_worker engine=updated pid={os.getpid()}", file=sys.stderr, flush=True)
        else:
            print(f"tela_worker engine=reused pid={os.getpid()}", file=sys.stderr, flush=True)
        self.options = list(options)
        return self.engine

    def free_vram(self):
        if self.engine is not None:
            if self.library.h3_free_vram(self.engine):
                raise RuntimeError(native_error(self.library.h3_error(self.engine)))

    def close_engine(self):
        if self.engine:
            self.library.h3_close(self.engine)
            self.engine = None
            self.options = None

    def close(self):
        try:
            self.close_engine()
        finally:
            if self._search is not None:
                try:
                    self._search.__exit__(None, None, None)
                except OSError:
                    pass
                self._search = None
            self.library = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_pcm(job, key):
    if job.get(key):
        import numpy as np

        return np.load(job[key], mmap_mode="r", allow_pickle=False), job[f"{key}_rate"]
    return None, 0


def populate_media(inputs, abi, guide, fps, guide_sound, guide_rate, sound, sound_rate, audio_refs=()):
    if guide is not None:
        if abi == 5 and sound is not None and not audio_refs:
            # Keep one external clip on the original guide-audio slot across ABI 5 releases.
            guide_sound = None
        frames, height, width = guide.shape[:3]
        if abi >= 4:
            video_type = GuideVideoV5 if abi == 5 else GuideVideo
            video = video_type(guide.ctypes.data_as(RGB), frames, width, height, fps)
            if guide_sound is not None:
                video.audio = guide_sound.ctypes.data_as(PCM)
                video.audio_samples, video.audio_channels = guide_sound.shape
                video.audio_rate = guide_rate
            inputs.guides = (video_type * 1)(video)
            inputs.guide_count = 1
        else:
            inputs.guide = guide.ctypes.data_as(RGB)
            inputs.guide_frames, inputs.guide_height, inputs.guide_width = frames, height, width
            inputs.guide_fps = fps
            if sound is None:
                sound, sound_rate = guide_sound, guide_rate
    if sound is not None:
        inputs.audio = sound.ctypes.data_as(PCM)
        inputs.audio_samples, inputs.audio_channels = sound.shape
        inputs.audio_rate = sound_rate
    if audio_refs:
        if abi != 5:
            raise ValueError(f"Multiple standalone reference audios require Tela v0.5.8 (H3 ABI 5). {UPGRADE_TELA_HINT}")
        inputs.audio_refs = (AudioRef * len(audio_refs))(*(
            AudioRef(audio.ctypes.data_as(PCM), audio.shape[0], rate, audio.shape[1])
            for audio, rate in audio_refs
        ))
        inputs.audio_ref_count = len(audio_refs)


def render(job, output, session=None):
    import numpy as np
    from PIL import Image

    sampling = "single-pass" if job.get("force_single_pass") else "auto"
    if sampling == "auto" and (job.get("window_settings") or {}).get("window_frames"):
        sampling = "manual-window"
    print(f"render_settings sampling={sampling} frames={job['frames']} "
          f"size={job['width']}x{job['height']} budget={job['vram_budget']}", file=sys.stderr, flush=True)
    path = Path(job["library"]).resolve()
    resident = session is not None
    with (nullcontext() if resident else dll_search_path(path)):
        if resident:
            library, abi, input_type = session.load(path)
        else:
            library = load_library(path)
            abi, input_type = bind(library)
        print(f"render_settings H3 ABI {abi} library={path} symbols={library.symbol_prefix}* "
              f"mode={'resident' if resident else 'oneshot'}", file=sys.stderr, flush=True)
        raw_options = generation_options(job, abi) if "sampler" in job else pika_options(job, abi)
        path_encoding = "utf-8" if library.symbol_prefix == "tela_" else "mbcs"
        options = [encode_native_option(option, path_encoding) for option in raw_options]
        native_options = (c.c_char_p * len(options))(*options)
        references = []
        for image_path in job["references"]:
            with Image.open(image_path) as image:
                references.append(np.array(image.convert("RGB")))
        picture_type = PictureV5 if abi == 5 else Picture
        pictures = (picture_type * len(references))(*(
            picture_type(img.ctypes.data_as(RGB), img.shape[1], img.shape[0], 0.0)
            for img in references
        ))
        inputs = input_type(
            prompt=job["prompt"].encode("utf-8"), width=job["width"], height=job["height"],
            frames=job["frames"], seed=job["seed"], sheets=pictures, sheet_count=len(pictures),
            cfg_scale=1.0,
        )
        guide = np.load(job["guide"], mmap_mode="r", allow_pickle=False) if job.get("guide") else None
        guide_sound, guide_rate = load_pcm(job, "guide_sound")
        sound, sound_rate = load_pcm(job, "sound")
        audio_refs = [(np.load(item["path"], mmap_mode="r", allow_pickle=False), item["rate"])
                      for item in job.get("audio_refs", ())]
        populate_media(inputs, abi, guide, job.get("guide_fps", 24), guide_sound, guide_rate, sound, sound_rate, audio_refs)
        if resident:
            engine = session.configure(raw_options, path_encoding)
        else:
            engine = library.h3_open(native_options, len(options))
            if not engine:
                raise RuntimeError(native_error(library.h3_error(None)))
        callback_ref = None
        progress_path = Path(job["progress_file"]) if job.get("progress_file") else None
        if progress_path is not None:
            fallback_steps = max(1, len(job.get("knots", "1,0").split(",")) - 1)
            progress = RenderProgress(fallback_steps, Path(output).with_suffix(".log"), abi)
            last_pair = None
            live_preview = None
            if job.get("live_preview"):
                if abi >= 4:
                    measure = library.h3_progress_event_bytes
                    measure.restype = c.c_size_t
                    if measure() == c.sizeof(ProgressEvent):
                        live_preview = LivePreview(job["live_preview"], path)
                if live_preview is None:
                    print("[tela:perf:warn] This Tela runtime cannot provide live previews.", file=sys.stderr, flush=True)

            def _on_progress(_ctx, event_ptr):
                nonlocal last_pair
                if not event_ptr:
                    return
                ev = event_ptr.contents
                pair = progress.update(ev.stage, ev.step, ev.steps, ev.block, ev.blocks)
                if live_preview is not None and ev.stage == 4 and pair is not None:
                    live_preview.submit(c.cast(event_ptr, c.POINTER(ProgressEvent)).contents, pair)
                if pair is None or pair == last_pair:
                    return
                last_pair = pair
                value, total = pair
                try:
                    progress_path.write_text(json.dumps({"value": value, "max": total}), encoding="utf-8")
                except OSError:
                    pass

            callback_ref = PROGRESS_FN(_on_progress)
            library.h3_set_progress(engine, c.cast(callback_ref, c.c_void_p), None)
        try:
            if abi >= 4:
                spec = OutputSpec()
                if library.h3_get_output_spec(engine, c.byref(spec)) or (spec.family, spec.latent_c, spec.fps) != (b"h3", 24, 24):
                    raise RuntimeError(f"Tela ABI {abi} did not report the expected MiniMax H3 output spec.")
            result = Outputs()
            if library.h3_render(engine, c.byref(inputs), c.byref(result)):
                raise RuntimeError(native_error(library.h3_error(engine)))
            shape = video_shape(result.width, result.height, result.frame_count, result.latent_floats)
            silent_mode = job.get("audio_mode") == "none"
            if not result.latent or not result.frames or (not silent_mode and (not result.audio or result.audio_samples < 1)):
                raise RuntimeError("Tela produced an incomplete video latent, preview or audio.")
            latent = np.ctypeslib.as_array(result.latent, shape=(result.latent_floats,)).reshape(shape)
            if result.audio and result.audio_samples > 0:
                audio = np.ctypeslib.as_array(result.audio, shape=(result.audio_samples * 2,)).reshape(-1, 2)
                audio_rate = result.audio_rate
            else:
                steps = max(1, (result.frame_count * 5) // 3)
                audio = np.zeros((steps * 800, 2), dtype=np.float32)
                audio_rate = 32000
            data = dict(latent=latent, audio=audio, audio_rate=audio_rate)
            if job.get("preview", True):
                frames_shape = (result.frame_count, result.height, result.width, 3)
                data["frames"] = np.ctypeslib.as_array(result.frames, shape=(int(np.prod(frames_shape)),)).reshape(frames_shape)
            np.savez(output, **data)
        finally:
            if callback_ref is not None:
                library.h3_set_progress(engine, None, None)
            if not resident:
                # 常驻会话由 EngineSession 统一 close，这里只清进度回调。
                library.h3_close(engine)


def replay(job, output, session=None):
    """二采：用 request.safetensors 回放一次精修（等价 CLI 的 `--request`，v2.228）。

    与 render() 共享同一个 EngineSession 时，一采 <-> 二采 的切换只是
    h3_set 重配（实测 0.1 s），权重不重载。
    """
    import numpy as np
    from safetensors.numpy import save_file

    path = Path(job["library"]).resolve()
    resident = session is not None
    with (nullcontext() if resident else dll_search_path(path)):
        if resident:
            library, abi, input_type = session.load(path)
        else:
            library = load_library(path)
            abi, input_type = bind(library)
        print(f"render_settings mode={'resident' if resident else 'oneshot'} replay=1 "
              f"abi={abi} symbols={library.symbol_prefix}*", file=sys.stderr, flush=True)
        path_encoding = "utf-8" if library.symbol_prefix == "tela_" else "mbcs"
        raw_options = list(job.get("options") or ())
        if resident:
            engine = session.configure(raw_options, path_encoding)
        else:
            encoded = [encode_native_option(option, path_encoding) for option in raw_options]
            argv = (c.c_char_p * len(encoded))(*encoded)
            engine = library.h3_open(argv, len(encoded))
            if not engine:
                raise RuntimeError(native_error(library.h3_error(None)))
        shape = tuple(job["latent_shape"])
        inputs = input_type(request=os.fsencode(job["request"]))
        try:
            result = Outputs()
            if library.h3_render(engine, c.byref(inputs), c.byref(result)):
                raise RuntimeError(native_error(library.h3_error(engine)))
            expected = 1
            for size in shape:
                expected *= int(size)
            if not result.latent or result.latent_floats != expected:
                raise RuntimeError(f"Tela 回放返回 {result.latent_floats} 个 latent 值，期望 {expected}。")
            latent = np.ctypeslib.as_array(result.latent, shape=(result.latent_floats,)).reshape(shape)
            save_file({"video": latent.copy()}, output)
        finally:
            if not resident:
                library.h3_close(engine)


def serve_worker():
    """常驻 worker（v2.227）：stdin 每行一条 JSON，结果写回 response 文件。

    operation:
      render   渲染一段（config=render.json 路径，output=npz 路径）
      park     让出显存但保留引擎（ComfyUI 申请显存时由宿主侧触发）
      stop     退出

    任何一次渲染失败都写 ok=false 并结束进程：宿主持有者会关掉 worker、
    回退到一次性 spawn，不会让坏状态留在常驻进程里。
    """
    import traceback

    home = Path.cwd()
    with EngineSession() as session:
        for line in sys.stdin.buffer:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            operation = message.get("operation")
            response = Path(message["response"])
            if operation == "stop":
                return
            result = {"ok": True}
            try:
                if operation == "park":
                    session.free_vram()
                    print("tela_worker engine=parked", file=sys.stderr, flush=True)
                elif operation == "render":
                    config = Path(message["config"])
                    job = json.loads(config.read_text(encoding="utf-8"))
                    os.chdir(config.parent)
                    try:
                        for key in ("first_frame", "last_frame"):
                            if job.get(key):
                                job[key] = str(Path(job[key]).resolve())
                        if job.get("request"):
                            replay(job, message["output"], session)
                        else:
                            render(job, message["output"], session)
                    finally:
                        os.chdir(home)
                else:
                    raise ValueError(f"未知的 Tela worker 命令: {operation}")
            except Exception as error:  # noqa: BLE001 - 任何异常都必须回报并退出
                traceback.print_exc()
                session.close_engine()
                result = {"ok": False, "message": f"{type(error).__name__}: {error}"}
            pending = response.with_suffix(".tmp")
            pending.write_text(json.dumps(result), encoding="utf-8")
            pending.replace(response)
            if not result["ok"]:
                return


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        serve_worker()
    elif sys.argv[1] in ("--abi", "--verify-abi"):
        path = Path(sys.argv[2]).resolve()
        with dll_search_path(path):
            library = load_library(path)
            print(bind(library)[0] if sys.argv[1] == "--verify-abi" else library_abi(library))
    else:
        config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        render(config, sys.argv[2])
