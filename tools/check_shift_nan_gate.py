# -*- coding: utf-8 -*-
"""v14.590 自检: shift_video=0 → sigma_max=0/0=nan → `KeyError: nan` 的闸门。

背景(2026-12-20 实机): 老工作流(v2.131 时代)把 shift_video 存成 0.0, 一采直接崩在
ComfyUI 主程序 comfy/ldm/minimax/model.py:rows_to_mod_index 的 `t_row[nan]`
→ KeyError: nan。链条: ModelSamplingAV(shift=0) → time_snr_shift(0,1.0)=0/0=nan
→ sigma_max=nan, sigma_min=0 → beta 调度按 sigmas 缓冲取点 → σ 表全 nan
→ x0/timestep nan → denoise_mask 行值 nan → 主程序拿 nan 当 dict 键查(nan != nan)。

本工具做三件事:
  1) 用 ComfyUI 自己的 ModelSamplingAV + comfy.samplers 复算 shift=0 与 shift=12 的 σ 表,
     断言 0 必 nan、12 必须等于仓库既有记录的那条 6/8 步 beta 曲线(逐位);
  2) 断言 extender.py 里四道闸门都在(入口归一 / 注入前归一 / 注入后 σ 复查 / 落盘前归一
     + 采样前 σ 闸门), 防止以后被重构掉;
  3) 把对照表打出来留档。

用法: <ComfyUI python> tools\\check_shift_nan_gate.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PLUG))   # ...\ComfyUI
sys.path.insert(0, COMFY_ROOT)

import torch                                     # noqa: E402
import comfy.samplers                            # noqa: E402
from comfy.model_sampling import ModelSamplingAV  # noqa: E402

# 仓库 CHANGELOG / tools/check_pipeline_recipes.py 记录的 shift 12 基线
BETA6_SHIFT12 = [1.0, 0.99173, 0.96936, 0.92336, 0.82061, 0.54871, 0.0]
BETA8_SHIFT12 = [1.0, 0.99499, 0.98251, 0.96074, 0.92336, 0.85529, 0.72073, 0.42491, 0.0]

PASS = []


def check(name, ok, detail=""):
    PASS.append(bool(ok))
    print(("[PASS] " if ok else "[FAIL] ") + name + (("  | " + str(detail)) if detail else ""))


def sample_ms(shift, audio=None):
    ms = ModelSamplingAV()
    ms.set_parameters(shift=float(shift), audio_shift=(None if audio is None else float(audio)))
    return ms


# ── 1) 离线复算: shift=0 必 nan ──────────────────────────────────────────
bad = sample_ms(0.0, 8.0)
check("shift=0 → sigma_min=0.0", float(bad.sigma_min) == 0.0, float(bad.sigma_min))
check("shift=0 → sigma_max=nan", float(bad.sigma_max) != float(bad.sigma_max), float(bad.sigma_max))
check("shift=0 → sigmas 缓冲含 nan", not bool(torch.isfinite(bad.sigmas).all()))
bad6 = comfy.samplers.calculate_sigmas(bad, "beta", 6).cpu().tolist()
check("shift=0 → 6 步 beta 首点 nan(实机 σ0=nan)", bad6[0] != bad6[0], [round(v, 5) for v in bad6])

# ── 2) 离线复算: shift=12 必须是仓库既有曲线 ─────────────────────────────
good = sample_ms(12.0, 8.0)
check("shift=12 → sigmas 缓冲全有限", bool(torch.isfinite(good.sigmas).all()))
check("shift=12 → sigma_max=1.0", abs(float(good.sigma_max) - 1.0) < 1e-9, float(good.sigma_max))
check("shift=12 / audio 8 → audio_scale=1.5", abs(float(good.audio_scale) - 1.5) < 1e-9,
      float(good.audio_scale))
g6 = [round(float(v), 5) for v in comfy.samplers.calculate_sigmas(good, "beta", 6).cpu().tolist()]
g8 = [round(float(v), 5) for v in comfy.samplers.calculate_sigmas(good, "beta", 8).cpu().tolist()]
check("shift=12 → 6 步 beta = 既有记录(末位 0.54871)", g6 == BETA6_SHIFT12, g6)
check("shift=12 → 8 步 beta = 既有记录", g8 == BETA8_SHIFT12, g8)
off3 = sample_ms(12.0, 3.0)
check("shift=12 / audio 3(官方) → audio_scale=4.0", abs(float(off3.audio_scale) - 4.0) < 1e-9,
      float(off3.audio_scale))

# ── 3) 源码闸门在位 ─────────────────────────────────────────────────────
with open(os.path.join(PLUG, "extender.py"), "r", encoding="utf-8") as f:
    src = f.read()

check("入口归一: shift_video 非有限/<=0 → 12.0",
      "if not math.isfinite(shift_video) or shift_video <= 0.0:" in src)
check("注入层归一: 兜底钉 12.0 且写明原生 shift 是 1.0", "_fb = 12.0" in src
      and "the flow shift is unused" in src)
check("注入后 σ 复查: ms.sigmas 非有限就整块回退",
      "bool(torch.isfinite(_msig).all())" in src)
check("落盘前二次归一(覆盖层写回 0.0 也钉回)",
      "覆盖层把 shift_video 改成" in src)
check("采样前 σ 闸门: 抛可读错误而不是 KeyError: nan",
      "H3 sigma 表出现 nan/inf" in src and "KeyError: nan" in src)
check("闸门版本标记 v14.590", src.count("v14.590") >= 5, src.count("v14.590"))

print()
print("对照(shift=12 / audio=8):")
print("  6 步 beta:", g6)
print("  8 步 beta:", g8)
print("对照(shift=0 / audio=8) — 崩的那条:")
print("  6 步 beta:", [round(v, 5) for v in bad6])
print()
if all(PASS):
    print("全部通过: %d/%d  shift_nan 闸门" % (sum(PASS), len(PASS)))
else:
    print("存在 FAIL: %d/%d" % (sum(PASS), len(PASS)))
    sys.exit(1)
