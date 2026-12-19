#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成片级去格纹（v14.598 / 2026-12-19）

背景：H3 二采走 3D latent 放大器后，成片会带 12~16px 的 45° 交叉织纹
（放大器 2x2 格栅的 Nyquist 残留）。实测把低噪腿从 2 步加到 10 步、换 fp16 VAE、
在 latent 里扣棋盘分量都洗不掉——采样器会把它当织物纹理重新画实。
唯一稳定的除根点是在**解码后的画面上**，只压 11~17px 这一窄圈频带。

做法：逐帧 2D FFT → 三个窄环陷波 (1/11.5, 1/13.5, 1/16 cyc/px) → 反变换
      → 轻度 unsharp 补回锐度。音频原样 stream copy，不动。

用法：
  python tools/delattice_video.py in.mp4 out.mp4 [--lam 0.85] [--sharpen 0.4]

注意：这是"交付级"补救，不是采样级根治；采样侧仍建议保留 6+2 基线。
"""
import argparse
import os
import subprocess
import sys

import numpy as np

FFMPEG_CANDIDATES = [
    os.environ.get("FFMPEG_BIN", ""),
    r"C:\BSAI\ComfyUI-BSAI_pro_v44\python\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe",
]


def _ffmpeg():
    for p in FFMPEG_CANDIDATES:
        if p and os.path.exists(p):
            return p
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def _probe(path):
    ff = _ffmpeg()
    out = subprocess.run(
        [ff, "-hide_banner", "-i", path],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    ).stderr
    w = h = fps = None
    nb = None
    for line in out.splitlines():
        line = line.strip()
        if "Stream #" in line and "Video:" in line:
            import re
            m = re.search(r"(\d{2,5})x(\d{2,5})", line)
            if m:
                w, h = int(m.group(1)), int(m.group(2))
            m = re.search(r"(\d+(?:\.\d+)?)\s*fps", line)
            if m:
                fps = m.group(1)
            m = re.search(r"(\d+)\s*frames", out)
            if m:
                nb = int(m.group(1))
    return w, h, fps, nb


def _mask(h, w, lam):
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)

    def g(c, s):
        return np.exp(-0.5 * ((r - c) / s) ** 2)

    m = lam * (g(1 / 11.5, 0.005) + g(1 / 13.5, 0.005) + g(1 / 16.0, 0.005))
    return np.clip(m, 0.0, 0.90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--lam", type=float, default=1.0, help="陷波深度 0~1")
    ap.add_argument("--sharpen", type=float, default=0.5, help="补偿锐化量 0~1")
    ap.add_argument("--clarity", type=float, default=0.0, help="局部对比回补 0~1")
    a = ap.parse_args()

    w, h, fps, nb = _probe(a.src)
    if not w:
        sys.exit(f"无法解析视频尺寸: {a.src}")
    w -= w % 2
    h -= h % 2
    fps = fps or "24"
    print(f"[delattice] {os.path.basename(a.src)} {w}x{h} @{fps} frames={nb}")

    ff = _ffmpeg()
    dec = subprocess.Popen(
        [ff, "-v", "error", "-i", a.src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [ff, "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-i", a.src,
         "-map", "0:v:0", "-map", "1:a:0?",
         "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-movflags", "+faststart", a.dst],
        stdin=subprocess.PIPE,
    )

    m = _mask(h, w, a.lam)[..., None]
    blur_k = None
    n = 0
    frame_bytes = w * h * 3
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.float32)
        f = np.fft.fftshift(np.fft.fft2(fr, axes=(0, 1)), axes=(0, 1))
        out = np.real(np.fft.ifft2(np.fft.ifftshift(f * (1.0 - m), axes=(0, 1)), axes=(0, 1)))
        img = np.clip(out, 0, 255)
        if a.sharpen > 0 or a.clarity > 0:
            # 3x3 高斯模糊后做 unsharp (细部锐化)
            if blur_k is None:
                k = np.array([1, 2, 1], np.float32)
                k = np.outer(k, k)
                blur_k = k / k.sum()
            pad = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
            b = (pad[:-2, :-2] * blur_k[0, 0] + pad[:-2, 1:-1] * blur_k[0, 1] + pad[:-2, 2:] * blur_k[0, 2]
                 + pad[1:-1, :-2] * blur_k[1, 0] + pad[1:-1, 1:-1] * blur_k[1, 1] + pad[1:-1, 2:] * blur_k[1, 2]
                 + pad[2:, :-2] * blur_k[2, 0] + pad[2:, 1:-1] * blur_k[2, 1] + pad[2:, 2:] * blur_k[2, 2])
            img = img + a.sharpen * (img - b)
            if a.clarity > 0:
                blur2_k = np.ones((13, 13), np.float32)
                blur2_k /= blur2_k.sum()
                pad2 = np.pad(img, ((6, 6), (6, 6), (0, 0)), mode="edge")
                from numpy.lib.stride_tricks import sliding_window_view
                big = sliding_window_view(pad2, (13, 13), axis=(0, 1)).mean(axis=(-1, -2))
                img = img + a.clarity * (img - big)
            img = np.clip(img, 0, 255)
        enc.stdin.write(img.astype(np.uint8).tobytes())
        n += 1
        if n % 30 == 0:
            print(f"[delattice]   {n} frames", flush=True)
    enc.stdin.close()
    dec.wait()
    enc.wait()
    print(f"[delattice] done {n} frames -> {a.dst}")


if __name__ == "__main__":
    main()
