"""pi-H3 / DWD bridge —— 把 T8 节点包的 pi-H3 适配器接进电影工厂档位。

设计原则（v2.183）：
  * 不改 T8 包任何代码，只按路径把它的四个模块拉进来复用；
  * 工厂侧只做三件事：把模型换成 adapter 打好的 clone、把 sigmas 换成 pi-H3 步表、
    （DWD 档）把一次采样包进 sample_with_pixels 取末步像素；
  * 任何一个环节失败都抛异常，由调用方整档退回原配方，绝不半途拼凑。

T8 侧语义（读源码确认，不是推测）：
  - `overlays(model, state, strength)`：dense 替换 + LoRA 因子，返回 (clone, head, coverage)；
    head 非空表示权重里带 DWD 像素头。
  - `attach(clone, head)`：挂 NativeDWD + `_run_blocks` 末步捕获 + OUTER_SAMPLE wrapper。
  - `schedule(ms, steps, min_raw, max_raw, tail)`：raw 时钟线性排布后映射成 sigmas，
    PROFILES = {"1.0 / 2 steps": (2,.93,.6), "1.0 / 4 steps": (4,.96,.6),
                "1.5 / 2 steps": (2,1.,.5), "1.5 / 4 steps": (4,1.,.5)}。
  - `sample_with_pixels(fn)`：跑完 fn 取 holder.pixels（[T,H,W,C] 0..1 half）。
"""
from __future__ import annotations

import importlib
import os
import sys
import types

_PKG = None
_ERR = ""


def _pack_dir() -> str:
    """T8 包目录：与本插件同级的 custom_nodes/comfyui-minimax-h3-audio-T8/h3_t8。"""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "comfyui-minimax-h3-audio-T8", "h3_t8")


def load_pack():
    """把 T8 的 h3_t8 目录当成命名空间包导入，返回 (contract, dwd, sol)。"""
    global _PKG, _ERR
    if _PKG is not None:
        return _PKG
    pkg_dir = _pack_dir()
    if not os.path.isdir(pkg_dir):
        _ERR = f"未找到 T8 pi-H3 包目录: {pkg_dir}"
        raise RuntimeError(_ERR)
    name = "bsai_t8_pih3"
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [pkg_dir]
        sys.modules[name] = mod
    try:
        contract = importlib.import_module(name + ".pih3_contract")
        dwd = importlib.import_module(name + ".pih3_dwd")
    except Exception as exc:  # 依赖 comfy 的模块只能在 ComfyUI 内导入
        _ERR = f"加载 T8 pi-H3 模块失败: {type(exc).__name__}: {exc}"
        raise RuntimeError(_ERR) from exc
    _PKG = (contract, dwd)
    return _PKG


def profiles() -> dict:
    contract, _ = load_pack()
    return dict(contract.PROFILES)


def default_adapter() -> str:
    """挑一个 pi-H3 适配器：优先 1.5 / 4 steps 的 DWD 版，其次任意 pi_h3_*。"""
    try:
        import folder_paths
    except Exception:
        return ""
    names = [n for n in folder_paths.get_filename_list("loras") if "pi_h3" in n.lower()]
    if not names:
        return ""
    def rank(n: str):
        low = n.lower().replace("\\", "/")
        return (
            0 if "1_5_4step" in low else 1 if "1_5_2step" in low else 2,
            0 if "dwd" in low else 1,
            len(low),
        )
    return sorted(names, key=rank)[0]


def prepare(model, adapter: str, strength: float = 1.0, profile: str = "1.5 / 4 steps"):
    """给模型套 pi-H3 适配器并算好 sigmas。

    返回 (model2, sigmas, has_dwd, report)。has_dwd=True 时调用方需要走
    `wrap_sample()` 才能拿到末步像素；否则按普通 VAE 解码。
    """
    contract, dwd = load_pack()
    if not adapter:
        adapter = default_adapter()
    if not adapter:
        raise RuntimeError("未找到 pi-H3 适配器（models/loras 下没有 pi_h3_* 权重）")
    try:
        import folder_paths
        import comfy.utils
    except Exception as exc:
        raise RuntimeError(f"pi-H3 需要 ComfyUI 运行时: {exc}") from exc
    path = folder_paths.get_full_path("loras", adapter)
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"pi-H3 适配器不存在: {adapter}")
    state = comfy.utils.load_torch_file(path, safe_load=True)
    chosen, head, coverage = contract.overlays(model, state, float(strength))
    has_dwd = bool(head)
    if has_dwd:
        chosen = dwd.attach(chosen, head)
    prof = profiles()
    if profile not in prof:
        raise RuntimeError(f"未知 pi-H3 步表 {profile!r}，可选 {sorted(prof)}")
    steps, max_raw, tail = prof[profile]
    ms = chosen.get_model_object("model_sampling")
    sigmas = contract.schedule(ms, int(steps), 0.0, float(max_raw), float(tail))
    report = {
        "adapter": adapter,
        "profile": profile,
        "steps": int(steps),
        "dwd_head": has_dwd,
        "sigmas": [round(float(x), 5) for x in sigmas.tolist()],
        "coverage": {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in (coverage or {}).items()},
        "unmatched": list((coverage or {}).get("unmatched_tensors") or [])[:12],
    }
    return chosen, sigmas, has_dwd, report


def wrap_sample(fn):
    """DWD：跑完 fn 之后把末步像素一起取出来。返回 (result, pixels[T,H,W,C] 0..1)。"""
    _, dwd = load_pack()
    return dwd.sample_with_pixels(fn)


def last_error() -> str:
    return _ERR