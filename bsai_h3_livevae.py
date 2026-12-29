# -*- coding: utf-8 -*-
"""BSAI liveVAE-H3 —— 电影工厂的全局 VAE 渲染模式（LiveVAE 因果窗口流式 VAE）。

打开「BSAI liveVAE-H3」开关后，本模块把传给工厂的 video VAE 的 decode/encode 换成
LiveVAE-H3（MeiGen-AI/LiveVAE, arXiv 2611.34912）：因果窗口注意力 + 逐 latent 流式
KV cache，只解一次窗口就不必整段重算，因此比内置 H3 VAE 快数倍且不损失身份/细节。

口径（与内置 H3 VAE 的 comfy 包装一致，保证下游拿到的像素/隐变量含义不变）：
    decode: 归一化 latent (B,24,T,h,w) -> 像素 (B,3,frames,H,W) in [0,1]
    encode: 像素 (B,3,T,H,W) in [0,1]   -> 归一化 latent (B,24,T',h,w)
LiveVAE 自身输入输出都是 [-1,1]，这里在边界做 (x+1)/2 / (x*2-1)。

权重默认找 <models>/vae/LiveVAE/h3/{decoder,encoder}.safetensors，
可用环境变量 BSAI_LIVEVAE_H3_DIR 指向别处。权重缺失时 attach() 抛错，
由调用方（extender）打印告警并回退到内置 VAE，不会让渲染直接崩。

注意：上游官方实现依赖 natten + triton（仅 Linux 轮子），本机是 Windows + torch 2.11，
因此注意力内核走 vendor/livevae_torch 内的纯 PyTorch 精确等价实现（见该目录 __init__.py）。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional

import torch

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)


def _vendor():
    """懒加载插件内置的纯 PyTorch LiveVAE 实现（唯一包名 bsai_livevae_vendor）。"""
    import bsai_livevae_vendor as _pkg  # noqa: WPS433
    return _pkg

LOG_PREFIX = "[H3 LiveVAE]"

# h3 架构参数（等价于上游 configs/h3.json）
_H3_COMMON = dict(
    latent_channels=24,
    latent_mean=[
        0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
        -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
        -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
        -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
        -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
        -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
    ],
    latent_std=[
        1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
        1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
        0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
        0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
        2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
        3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
    ],
    patch_size=16,
    patch_size_t=4,
    frames_per_latent=(1, 4, 4, 4, 4),
    frames_per_latent_repeat=True,
    rope_theta=10000.0,
    rope_axes_dim=(16, 16, 16),
    rope_time_unit="frame",
    rope_time_scale=1.6666667,
    rope_spatial_step=0.5333333,
    rope_precision="bfloat16",
    num_attention_heads=32,   # encoder；decoder 覆盖为 40
    attention_head_dim=64,
    window_size=(2, 7, 7),
    num_register_tokens=4,
    ffn_mult=4,
    norm_eps=1e-05,
    backend="torch",
)
_ENCODER_LAYERS, _DECODER_LAYERS = 12, 12
_PATCH = 16
_TPL = 4

_state_lock = threading.Lock()


def _log(msg: str) -> None:
    print(f"{LOG_PREFIX} {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- 权重定位

def _candidate_dirs():
    env = os.environ.get("BSAI_LIVEVAE_H3_DIR", "").strip()
    if env:
        yield env
    roots = []
    try:
        import folder_paths  # ComfyUI
        roots.extend(folder_paths.get_folder_paths("vae"))
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    roots.append(os.path.join(here, "models", "vae"))
    roots.append(os.path.join(os.path.dirname(os.path.dirname(here)), "models", "vae"))
    for root in roots:
        yield os.path.join(root, "LiveVAE", "h3")
        yield root


def _resolve_weights():
    """返回 (decoder_path, encoder_path, dir)；找不到返回 (None, None, None)。"""
    for folder in _candidate_dirs():
        if not folder or not os.path.isdir(folder):
            continue
        dec = os.path.join(folder, "decoder.safetensors")
        enc = os.path.join(folder, "encoder.safetensors")
        if os.path.isfile(dec):
            return dec, (enc if os.path.isfile(enc) else None), folder
    return None, None, None


def available() -> bool:
    dec, _, _ = _resolve_weights()
    return bool(dec)


def status() -> str:
    dec, enc, folder = _resolve_weights()
    if not dec:
        return "未找到 LiveVAE-H3 权重 (models/vae/LiveVAE/h3/decoder.safetensors)"
    return f"decoder={os.path.basename(dec)} encoder={'有' if enc else '缺'} dir={folder}"


# ----------------------------------------------------------------------------------------------- 后端

class _Backend:
    _instance: Optional["_Backend"] = None

    def __init__(self) -> None:
        self._dec = None
        self._enc = None
        self._dec_path = None
        self._enc_path = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fallback_count = 0
        self.decode_calls = 0
        self.encode_calls = 0

    @classmethod
    def instance(cls) -> "_Backend":
        with _state_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # -- 模型装载 -------------------------------------------------------------
    @staticmethod
    def _build(kind: str, ckpt: str):
        pkg = _vendor()
        LiveVAEDecoder, LiveVAEEncoder = pkg.LiveVAEDecoder, pkg.LiveVAEEncoder
        cfg = dict(_H3_COMMON)
        cfg["num_layers"] = _DECODER_LAYERS if kind == "decoder" else _ENCODER_LAYERS
        cfg["num_attention_heads"] = 40 if kind == "decoder" else 32
        cls = LiveVAEDecoder if kind == "decoder" else LiveVAEEncoder
        model = cls(**cfg)
        from safetensors.torch import load_file
        state = load_file(ckpt, device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        model.eval().requires_grad_(False)
        return model

    def _ensure_vram(self, kind: str) -> None:
        """上卡前按 ComfyUI 官方口径腾显存，余量不足直接抛错（由 attach 回退原 VAE）。

        2026-12-28 实测教训：只有 ~2.4GB 余量时把 2.5GB decoder 塞进 GPU 不会报错，
        而是走 CUDA 系统内存回退，320x192 的小活儿也拖到几分钟不出结果 ——
        静默假死比大声失败糟糕得多，所以这里先 free_memory 再硬性校验。
        """
        if self._device.type != "cuda":
            return
        weights_gb = 2.53 if kind == "decoder" else 1.62
        need = int((weights_gb + 1.5) * (1024 ** 3))
        try:
            import comfy.model_management as _mm  # ComfyUI 会卸载/让位已驻留模型
            _mm.free_memory(need, self._device)
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            free, _total = torch.cuda.mem_get_info()
        except Exception:
            return
        if free < need:
            raise RuntimeError(
                f"LiveVAE-H3 显存不足: 需要 {need / 2 ** 30:.1f}GB, 当前可用 {free / 2 ** 30:.1f}GB")

    def _get(self, kind: str):
        dec_path, enc_path, _ = _resolve_weights()
        if kind == "decoder":
            if self._dec is None:
                if not dec_path:
                    raise FileNotFoundError("LiveVAE-H3 decoder.safetensors 不存在")
                t0 = time.time()
                self._dec = self._build("decoder", dec_path)
                self._dec_path = dec_path
                _log(f"decoder 权重装载 {time.time() - t0:.1f}s ({os.path.basename(dec_path)})")
            if self._dec.register_tokens.device != self._device:
                self._ensure_vram("decoder")
                self._dec.to(device=self._device, dtype=torch.bfloat16)
            return self._dec
        if self._enc is None:
            if not enc_path:
                raise FileNotFoundError("LiveVAE-H3 encoder.safetensors 不存在")
            t0 = time.time()
            self._enc = self._build("encoder", enc_path)
            self._enc_path = enc_path
            _log(f"encoder 权重装载 {time.time() - t0:.1f}s ({os.path.basename(enc_path)})")
        if self._enc.register_tokens.device != self._device:
            self._ensure_vram("encoder")
            self._enc.to(device=self._device, dtype=torch.bfloat16)
        return self._enc

    def release(self, kind: str = "all") -> None:
        """把权重挪回 CPU，给采样腾显存（再次使用会自动搬回 GPU）。"""
        try:
            if kind in ("all", "decoder") and self._dec is not None:
                self._dec.cpu()
            if kind in ("all", "encoder") and self._enc is not None:
                self._enc.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- 解码 / 编码 ----------------------------------------------------------
    def decode(self, latent: torch.Tensor, tag: str = "") -> torch.Tensor:
        latent_span = _vendor().latent_span
        if latent.ndim != 5:
            raise ValueError(f"LiveVAE decode 需要 5D latent (B,24,T,h,w)，收到 {tuple(latent.shape)}")
        batch, channels, num_latents, gh, gw = latent.shape
        if channels != _H3_COMMON["latent_channels"]:
            raise ValueError(f"LiveVAE decode 需要 24 通道隐变量，收到 {channels}")
        dec = self._get("decoder")
        dec.reset()
        spans = [latent_span(_H3_COMMON["frames_per_latent"], True, j) for j in range(num_latents)]
        total = int(sum(spans))
        out = torch.empty((batch, 3, total, gh * _PATCH, gw * _PATCH), dtype=torch.float32)
        pos = 0
        t_all = time.time()
        with torch.inference_mode():
            for j in range(num_latents):
                t0 = time.time()
                z = latent[:, :, j:j + 1].to(device=self._device, dtype=torch.bfloat16)
                pixels = dec(z)
                if isinstance(pixels, dict):
                    pixels = pixels.get("video") or next(iter(pixels.values()))
                count = int(pixels.shape[2])
                out[:, :, pos:pos + count] = pixels.detach().float().cpu()
                pos += count
                del z, pixels
                if num_latents >= 8:
                    done = pos / max(1, total)
                    _log(f"{tag} 解码 latent {j + 1}/{num_latents} {time.time() - t0:.2f}s "
                         f"({done * 100:.0f}%, 累计 {time.time() - t_all:.1f}s)")
        if pos != total:
            out = out[:, :, :pos]
        out.add_(1.0).div_(2.0).clamp_(0.0, 1.0)   # LiveVAE 输出 [-1,1] -> comfy 口径 [0,1]
        self.decode_calls += 1
        _log(f"{tag} LiveVAE-H3 解码完成: {num_latents} latent -> {int(out.shape[2])} 帧 "
             f"{int(out.shape[4])}x{int(out.shape[3])}, {time.time() - t_all:.2f}s")
        # comfy 视频 VAE decode 的真机口径是 (B,T,H,W,C)，插件全链按这个解包，必须一致
        return out.movedim(1, -1)

    def encode(self, frames: torch.Tensor, tag: str = "") -> torch.Tensor:
        latent_span = _vendor().latent_span
        if frames.ndim == 4:
            frames = frames.unsqueeze(2)
        if frames.ndim != 5:
            raise ValueError(f"LiveVAE encode 需要 (B,3,T,H,W)，收到 {tuple(frames.shape)}")
        enc = self._get("encoder")
        enc.reset()
        num_frames = int(frames.shape[2])
        pieces = []
        t_all = time.time()
        with torch.inference_mode():
            for idx in range(num_frames):
                x = frames[:, :, idx:idx + 1].to(device=self._device, dtype=torch.bfloat16)
                x = x.mul(2.0).sub(1.0)          # comfy 口径 [0,1] -> LiveVAE 的 [-1,1]
                z = enc(x)
                if z.shape[2] > 0:
                    pieces.append(z.detach().float())
                del x
        self.encode_calls += 1
        if not pieces:
            gh, gw = int(frames.shape[3]) // _PATCH, int(frames.shape[4]) // _PATCH
            return torch.zeros((int(frames.shape[0]), 24, 0, gh, gw), dtype=torch.float32)
        out = torch.cat(pieces, dim=2)
        _log(f"{tag} LiveVAE-H3 编码完成: {num_frames} 帧 -> {int(out.shape[2])} latent, {time.time() - t_all:.2f}s")
        return out


# ----------------------------------------------------------------------------------------------- 接到工厂的 vae 对象

def attach(vae, tag: str = "") -> object:
    """把 vae 实例的 decode/encode 换成 LiveVAE-H3（原地改写方法，其它属性/patcher 保持原样）。

    权重缺失时抛异常，由调用方决定是否回退。
    """
    if vae is None:
        raise RuntimeError("LiveVAE-H3: 没有接上 vae 对象")
    # 2x 打包解码器(12 通道 + pixel_shuffle)不是同一个解码层: 直接接管会把
    # 2K 档的画布降回 1x, 等于篡改用户画布尺寸 —— 宁可不接管。
    if "hypervae" in type(vae).__name__.lower():
        raise RuntimeError(
            f"LiveVAE-H3 不接管 {type(vae).__name__}: 该解码器自带 2x 像素重排, 接管会把画布降回 1x")
    if getattr(vae, "_bsai_livevae_attached", False):
        return vae
    dec_path, _, folder = _resolve_weights()
    if not dec_path:
        raise FileNotFoundError(f"LiveVAE-H3 权重未就绪: {status()}")

    backend = _Backend.instance()
    orig_decode = vae.decode
    orig_encode = vae.encode
    model_tag = tag or "clip"

    def decode(samples_in, *args, **kwargs):
        try:
            return backend.decode(samples_in, tag=model_tag)
        except Exception as error:  # noqa: BLE001 - 出片优先，失败退回内置 VAE 并大声记录
            backend.fallback_count += 1
            _log(f"❌ {model_tag} LiveVAE 解码失败，回退内置 H3 VAE: {error}")
            return orig_decode(samples_in, *args, **kwargs)

    def encode(pixel_samples, *args, **kwargs):
        try:
            return backend.encode(pixel_samples, tag=model_tag)
        except Exception as error:  # noqa: BLE001
            backend.fallback_count += 1
            _log(f"❌ {model_tag} LiveVAE 编码失败，回退内置 H3 VAE: {error}")
            return orig_encode(pixel_samples, *args, **kwargs)

    vae.decode = decode
    vae.encode = encode
    vae._bsai_livevae_attached = True
    vae._bsai_livevae_backend = backend
    _log(f"已接管 {model_tag} 的 video VAE: {os.path.basename(dec_path)} @ {folder}")
    return vae


def detach(vae) -> None:
    if vae is None or not getattr(vae, "_bsai_livevae_attached", False):
        return
    for name in ("decode", "encode"):
        try:
            delattr(vae, name)
        except Exception:
            pass
    for name in ("_bsai_livevae_attached", "_bsai_livevae_backend"):
        try:
            delattr(vae, name)
        except Exception:
            pass


def release_for_sampling(tag: str = "") -> None:
    """采样前腾显存：把 LiveVAE 权重挪回 CPU（解码时自动搬回）。"""
    inst = _Backend._instance
    if inst is not None:
        inst.release("all")
        _log(f"{tag} 权重已挪回 CPU 等待解码")


def summary() -> str:
    inst = _Backend._instance
    if inst is None:
        return "liveVAE-H3 未启用"
    return (f"liveVAE-H3 调用: decode={inst.decode_calls} encode={inst.encode_calls} "
            f"回退={inst.fallback_count}")