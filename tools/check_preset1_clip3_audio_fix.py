#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v2.340 / v2.341 自检：预设①「clip3 画质」与「全部音频」两处修复是否接线完整。

跑法：
    python tools/check_preset1_clip3_audio_fix.py

2027-01-01 真机取证（预设① job 2538，四段 1920x1088）：
  · clip3（index=2）满屏细密斜网格 + 边缘重影 + 发虚 —— 日志里那一段
    `Refine 3D upscaler 失败(CUDA error: invalid argument), fallback bislerp`，
    只有它静默降级成插值放大；
  · 四段音频响度差到 38dB（-21.8 / -13.8 削波 / -13.8 贴顶 / -38.2），
    且 0-100Hz 占 40~47% 能量（低频轰鸣）。

检查项（任一失败即 exit 1）：
 1. 3D 放大器重试封装 `_ff_upscale_video_latent_resilient` 存在，且是**唯一**调用点；
 2. 放大器时间窗改为每次现读 env（BSAI_H3_AMP_WIN / BSAI_H3_AMP_CTX），重试才降得下来；
 3. 插值兜底会扣 2x2 棋盘分量（BSAI_H3_6P2_DELATTICE_FALLBACK，默认 0.6）；
 4. `_audio_makegood` 存在，并在 `_encode_and_store` 里**峰值归一之前**被调用；
 5. 音频治理的两条关键行为在合成信号上跑通：低频带降下去、RMS 归到 -20dBFS、
    近静音段不被放大；
 6. 没有动预设口径：extender.py 里预设① 的 6+2 硬锁与 honor_manual_steps 分支原样保留。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(HERE, "extender.py")
MCD = os.path.join(HERE, "motion_context_disk.py")
fails: list[str] = []


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def bad(msg: str) -> None:
    fails.append(msg)
    print(f"  [FAIL] {msg}")


def read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def main() -> int:
    ext = read(EXT)
    mcd = read(MCD)

    print("[1] 3D 放大器失败重试封装")
    if "def _ff_upscale_video_latent_resilient(" in ext:
        ok("_ff_upscale_video_latent_resilient 已定义")
    else:
        bad("缺少 _ff_upscale_video_latent_resilient")
    calls_resilient = ext.count("_ff_upscale_video_latent_resilient(")
    # 只数「真调用行」，注释里的名字不算（10701/10725 是历史注释）
    plain_sites = []
    for ln in ext.splitlines():
        st = ln.strip()
        if "_ff_upscale_video_latent(" in ln and not st.startswith("#"):
            plain_sites.append(st)
    if calls_resilient >= 2 and len(plain_sites) == 3:
        ok(f"调用点已切到封装：封装定义+调用 {calls_resilient} 处，"
           f"直调只剩 定义+封装内部(直通/重试) {len(plain_sites)} 处")
    else:
        bad(f"调用点未切换：resilient={calls_resilient} 直调行={len(plain_sites)}（期望 2/3）；"
            f"{plain_sites[:4]}")
    for lv in ("primary", "reload", "safewin"):
        if f'"{lv}"' in ext:
            ok(f"重试级别 {lv} 在")
        else:
            bad(f"缺少重试级别 {lv}")

    print("[2] 放大器时间窗按调用现读 env")
    if 'os.environ.get("BSAI_H3_AMP_WIN"' in ext and 'os.environ.get("BSAI_H3_AMP_CTX"' in ext:
        ok("BSAI_H3_AMP_WIN / BSAI_H3_AMP_CTX 已接入")
    else:
        bad("时间窗仍写死常量，重试无法降窗")
    if "if int(T) > _amp_win:" in ext and "_amp_win, _amp_ctx," in ext:
        ok("窗口分块调用用的是现读的 _amp_win / _amp_ctx")
    else:
        bad("窗口分块调用没换成 _amp_win / _amp_ctx")

    print("[3] 插值兜底去织纹")
    if "def _ff_delattice_nyquist(" in ext:
        ok("_ff_delattice_nyquist 已定义")
    else:
        bad("缺少 _ff_delattice_nyquist")
    if 'BSAI_H3_6P2_DELATTICE_FALLBACK", "0.6"' in ext:
        ok("兜底去织纹默认 λ=0.6，env 可调")
    else:
        bad("兜底去织纹没接 lambda/env")

    print("[4] 音频通路治理接线")
    if "def _audio_makegood(" in mcd:
        ok("_audio_makegood 已定义")
    else:
        bad("缺少 _audio_makegood")
    try:
        i_am = mcd.index("wave = _audio_makegood(")
        i_pk = mcd.index("_pk = float(wave.detach().abs().max().item())")
        if i_am < i_pk:
            ok("_audio_makegood 位于峰值归一之前（v2.330 防削波仍在其后兜底）")
        else:
            bad("_audio_makegood 调用顺序晚于峰值归一")
    except ValueError:
        bad("_encode_and_store 里找不到 _audio_makegood 调用")

    print("[5] 音频治理行为（合成信号）")
    try:
        import numpy as np
        import torch
        src = mcd[mcd.index("def _audio_makegood"):
                  mcd.index("def _encode_corrected_segment_video_mp4")]
        ns = {"torch": torch, "os": os}
        exec(src, ns)
        fn = ns["_audio_makegood"]
        sr, n = 32000, 32000 * 6
        t = np.arange(n) / sr
        rng = np.random.default_rng(7)
        rumble = 0.5 * np.sin(2 * np.pi * 62 * t) + 0.2 * np.sin(2 * np.pi * 41 * t)
        voice = 0.2 * np.sin(2 * np.pi * 320 * t) + 0.02 * rng.standard_normal(n)
        x = np.stack([rumble + voice, rumble * 0.9 + voice]).astype("float32")
        out = fn(torch.from_numpy(x).unsqueeze(0), sr, tag="selftest").squeeze(0).numpy()

        def low_ratio(y):
            sp = np.fft.rfft(y, axis=-1)
            f = np.fft.rfftfreq(n, 1 / sr)
            e = np.abs(sp) ** 2
            return float(e[:, f < 100].sum() / max(e.sum(), 1e-12))

        def rms_db(y):
            return 20 * np.log10(max(float(np.sqrt((y ** 2).mean())), 1e-12))

        lo0, lo1 = low_ratio(x), low_ratio(out)
        if lo1 < 0.05 <= lo0:
            ok(f"0-100Hz 能量 {lo0*100:.1f}% -> {lo1*100:.1f}%")
        else:
            bad(f"低频没降下来: {lo0*100:.1f}% -> {lo1*100:.1f}%")
        if abs(rms_db(out) + 20.0) <= 0.5:
            ok(f"RMS {rms_db(x):.1f} -> {rms_db(out):.1f}dBFS（目标 -20）")
        else:
            bad(f"RMS 未归到 -20dBFS: {rms_db(out):.1f}")
        if float(np.abs(out).max()) <= 1.0:
            ok(f"峰值 {np.abs(x).max():.2f} -> {np.abs(out).max():.2f}（≤1.0，不再硬切平）")
        else:
            bad(f"峰值仍溢出: {np.abs(out).max():.2f}")
        sil = (2e-5 * rng.standard_normal((2, n))).astype("float32")
        o2 = fn(torch.from_numpy(sil).unsqueeze(0), sr).squeeze(0).numpy()
        if rms_db(o2) < -60:
            ok(f"近静音段保持静音（{rms_db(sil):.0f} -> {rms_db(o2):.0f}dBFS，未放大底噪）")
        else:
            bad(f"近静音段被放大到 {rms_db(o2):.0f}dBFS")
    except Exception as e:  # noqa: BLE001
        bad(f"音频治理自测异常: {type(e).__name__}: {e}")

    print("[6] 预设口径未被改写")
    for token, label in (
        ("_BSAI_6P2_LOCK_HI_STEPS", "预设① 6+2 硬锁标记"),
        ("honor_manual_steps", "手动步数优先分支"),
        ("v2.213 预设① 口径", "预设① 既定取舍播报"),
    ):
        if token in ext:
            ok(f"{label} 原样保留")
        else:
            bad(f"{label} 不见了（可能被顺手改掉）")

    print()
    if fails:
        print(f"=== FAIL ({len(fails)} 项) ===")
        for m in fails:
            print("  -", m)
        return 1
    print("=== SYNC OK (clip3 放大器重试 + 音频通路治理 接线与行为自检通过) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
