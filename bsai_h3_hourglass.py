# -*- coding: utf-8 -*-
"""BSAI Hourglass 2K 适配层 —— 档「BSAI-Hourglass2K」专用。

上游实现原样暂存在 ``vendor/h3_hourglass/``（GPL-3.0，来源与哈希见同目录 NOTICE/PROVENANCE）。
本文件只做四件事，不复制上游算法：

1. **按文件加载**：``importlib`` 以包名 ``_bsai_hg_vendor`` 加载 vendor 子包，
   不往 ``sys.path`` 塞路径，也不依赖用户是否另装了 ComfyUI-H3-Hourglass。
2. **克隆 + 挂载**：``model.clone()`` 后 ``set_model_patch_replace(..., "dit", "double_block", i)``
   ``+ add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, ...)``，与上游节点 ``patch()`` 语义一致，
   但由档位自动驱动，工作流里不需要出现 Hourglass 节点。
3. **运行时画布守卫**：上游 ``merged_groups()`` 在宽/高不是 64 整数倍时**抛异常**，
   那会直接毁掉整段二采。这里在第一次前向时读 ``layout.signature``，
   不满足就整档退化为原生逐层直算（不报错、不降画质、不打乱用户画布）。
4. **同轮去重**：同一段 clip 里若有多处 guider 生成点，按 (基础模型, 参数指纹) 缓存克隆结果，
   避免同一个 MODEL 被挂两层 Hourglass（那会把 token 再并一次，语义就错了）。

不改任何上游判定：合并比例、自适应预算、人脸探针、时序保护一律由上游算法决定，
本层只传档位参数。
"""

from __future__ import annotations

import importlib.util as _ilu
import os
import sys
import weakref

_PKG_NAME = "_bsai_hg_vendor"
_PKG = None
_LOAD_ERR = None

# 质量预设（与上游节点 MiniMaxH3TokenHourglass 的默认值一致：
# first 6 / last 14 / face 9% / adaptive 16% / hierarchical on / temporal 0.2-0.3）。
_DEFAULTS = {
    "first_blocks": 6,
    "last_blocks": 14,
    "face_percent": 9.0,
    "adaptive_percent": 16.0,
    "hierarchical": True,
    "temporal_protection": 0.2,
    "temporal_consistency": 0.3,
    "detail_percent": 0.0,
    "tag": "",
}

# 基础模型 -> (参数指纹, 已挂载克隆)。weakref 键，模型被回收即自动失效。
_CACHE = weakref.WeakKeyDictionary()


def defaults() -> dict:
    """质量预设的一份拷贝，供档位分支与面板回填使用。"""
    return dict(_DEFAULTS)


def vendor_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "h3_hourglass")


def load(verbose: bool = True):
    """按文件加载 vendor 子包。失败只记一次，之后静默返回 None（渲染照常走原生）。"""
    global _PKG, _LOAD_ERR
    if _PKG is not None:
        return _PKG
    if _LOAD_ERR:
        return None
    try:
        d = vendor_dir()
        init = os.path.join(d, "__init__.py")
        if not os.path.isfile(init):
            raise RuntimeError("vendor/h3_hourglass/__init__.py 不存在")
        if _PKG_NAME in sys.modules:
            _PKG = sys.modules[_PKG_NAME]
            return _PKG
        spec = _ilu.spec_from_file_location(_PKG_NAME, init, submodule_search_locations=[d])
        if spec is None or spec.loader is None:
            raise RuntimeError("spec 构建失败")
        mod = _ilu.module_from_spec(spec)
        sys.modules[_PKG_NAME] = mod
        spec.loader.exec_module(mod)
        _PKG = mod
    except Exception as _e:
        _LOAD_ERR = f"{type(_e).__name__}: {_e}"
        if verbose:
            print(f"[H3 Extender] Hourglass 内置副本加载失败(二采照常原生直算): {_LOAD_ERR}", flush=True)
    return _PKG


def available() -> bool:
    return load(verbose=False) is not None


def reset_cache() -> None:
    """每轮渲染开头清一次：基础模型对象可能被上一个 clip 的克隆钉住引用。"""
    try:
        _CACHE.clear()
    except Exception:
        pass


def _cfg_sig(cfg: dict) -> tuple:
    return (
        int(cfg.get("first_blocks", _DEFAULTS["first_blocks"])),
        int(cfg.get("last_blocks", _DEFAULTS["last_blocks"])),
        round(float(cfg.get("face_percent", _DEFAULTS["face_percent"])), 3),
        round(float(cfg.get("adaptive_percent", _DEFAULTS["adaptive_percent"])), 3),
        bool(cfg.get("hierarchical", _DEFAULTS["hierarchical"])),
        round(float(cfg.get("temporal_protection", _DEFAULTS["temporal_protection"])), 3),
        round(float(cfg.get("temporal_consistency", _DEFAULTS["temporal_consistency"])), 3),
        round(float(cfg.get("detail_percent", _DEFAULTS["detail_percent"])), 3),
    )


class _CanvasGuard:
    """上游画布硬约束的运行时兜底。

    上游 ``merged_groups()`` 要求 ``latent_h//2`` 与 ``latent_w//2`` 都是偶数，
    等价于出片宽高均为 64 的整数倍；不满足时上游是 **raise ValueError**。
    本插件不能因为用户画布尺寸把整段二采炸掉，所以在第一次块调用时读
    ``layout.signature`` 判一次：不合格就让所有被替换的层直接走原生 ``original_block``。
    """

    def __init__(self, tag: str = ""):
        self.tag = str(tag or "")
        self.ok = None
        self.warned = False
        self.px = None
        self.tokens = None

    def check(self, args: dict) -> bool:
        if self.ok is not None:
            return self.ok
        try:
            _, steps, height, width, _ = args["layout"].signature
            rows, cols = int(height) // 2, int(width) // 2
            self.px = (int(width) * 16, int(height) * 16)
            self.tokens = int(steps) * rows * cols
            self.ok = bool(rows % 2 == 0 and cols % 2 == 0)
        except Exception as _e:
            self.ok = False
            self.warned = True
            print(f"[H3 Extender] Hourglass{self.tag} 读取 layout 失败(退原生): {type(_e).__name__}: {_e}",
                  flush=True)
            return False
        if not self.ok and not self.warned:
            self.warned = True
            print(f"[H3 Extender] Hourglass{self.tag} 跳过: 画布 {self.px[0]}x{self.px[1]} 不是 64 的整数倍"
                  f"(上游合并要求 2x2 格行列均为偶数), 本段按原生 50 层直算, 画质与几何不变",
                  flush=True)
        return bool(self.ok)

    def wrap(self, fn):
        def call(args, extra):
            if not self.check(args):
                return extra["original_block"](args)
            return fn(args, extra)
        return call


def apply(model, cfg: dict | None = None, tag: str = "二采"):
    """把 Hourglass 挂到给定 MODEL 上，返回 (模型, 说明串)。

    说明串为空表示"什么都没做"（未加载 / 非 H3 / 全原生 / 命中缓存）。
    任何异常都由调用方兜住：本函数保证失败时返回原模型，绝不抛出渲染级错误。
    """
    pkg = load()
    if pkg is None or model is None:
        return model, ""
    c = defaults()
    for k, v in dict(cfg or {}).items():
        if v is not None and k in c:
            c[k] = v
    tag = str(c.get("tag") or tag or "二采")

    try:
        dm = model.get_model_object("diffusion_model")
    except Exception:
        return model, ""
    name = type(dm).__name__
    if name != "MiniMaxH3Model":
        return model, f"Hourglass{tag} 跳过: 当前模型是 {name}, 不是 MiniMax-H3"

    n_blocks = len(getattr(dm, "blocks", []) or [])
    first = int(c["first_blocks"])
    last = int(c["last_blocks"])
    if n_blocks <= 0 or first < 0 or last < 0 or (first + last) >= n_blocks:
        return model, f"Hourglass{tag} 跳过: 首 {first} + 尾 {last} 已覆盖 {n_blocks} 层, 没有可合并的中段"

    sig = _cfg_sig(c) + (n_blocks,)
    try:
        hit = _CACHE.get(model)
    except Exception:
        hit = None
    if hit is not None and hit[0] == sig:
        return hit[1], ""

    faces = None
    try:
        if float(c["face_percent"]) > 0:
            faces = pkg.FaceProbe(float(c["face_percent"]))
    except Exception as _fe:
        print(f"[H3 Extender] Hourglass{tag} 人脸探针不可用(按无人脸继续): "
              f"{type(_fe).__name__}: {_fe}", flush=True)
        faces = None

    hg = pkg.Hourglass(
        dm, first, last,
        1.0, 0.0, False,                      # start_sigma / end_sigma / keep_norm
        float(c["detail_percent"]),
        faces,
        None,                                 # native_every=0 -> 不要 DetailMemory
        0.0, 0,                               # size_bias / light_blocks
        float(c["adaptive_percent"]),
        bool(c["hierarchical"]),
        0,                                    # preserve_audio
        float(c["temporal_protection"]),
        float(c["temporal_consistency"]),
    )
    patched = model.clone()
    guard = _CanvasGuard(tag)
    merged_layers = hg.stop - hg.begin + 1
    for i in range(hg.begin, hg.stop + 1):
        patched.set_model_patch_replace(guard.wrap(hg.block(i)), "dit", "double_block", i)
    import comfy.patcher_extension as _pe
    patched.add_wrapper_with_key(_pe.WrappersMP.DIFFUSION_MODEL, "bsai_hourglass2k", hg.wrapper)
    try:
        _CACHE[model] = (sig, patched)
    except Exception:
        pass
    note = (f"Hourglass{tag} 挂载完成: 原生首 {first} 层 + 合并中段 {merged_layers} 层"
            f"({hg.begin}..{hg.stop}) + 原生尾 {last} 层; "
            f"face={c['face_percent']}% adaptive={c['adaptive_percent']}% "
            f"hier={'on' if c['hierarchical'] else 'off'} "
            f"temporal={c['temporal_protection']}/{c['temporal_consistency']}")
    return patched, note


def describe(cfg: dict | None = None) -> str:
    """一行摘要，用于档位启动日志。"""
    c = defaults()
    for k, v in dict(cfg or {}).items():
        if v is not None and k in c:
            c[k] = v
    return (f"首 {c['first_blocks']} 层原生 + 中段合并 + 尾 {c['last_blocks']} 层原生, "
            f"face {c['face_percent']}% / adaptive {c['adaptive_percent']}%"
            + (" / hierarchical" if c["hierarchical"] else ""))


def canvas_ok(width: int, height: int) -> bool:
    """按像素判定是否为上游可用画布（64 的整数倍）。"""
    try:
        return int(width) % 64 == 0 and int(height) % 64 == 0
    except Exception:
        return False
