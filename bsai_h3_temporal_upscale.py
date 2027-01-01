"""BSAI H3 时序放大档内核（Temporal Upscaler 4x）—— 电影工厂内置桥。

对应渲染管道档：`BSAI H3_Temporal_Upscaler_4x`

原理（MiniMax H3 的 3D VAE 在时间维压缩 4 倍，快速肢体/刀剑/翻腾/甩镜会被
平均成拖影与残影）：
  ① 把一采 latent 的**高运动段**沿时间轴膨胀（最多 4x），插入的 token 由
     De-Smear V2 时序重采样网络（DeGhostTemporalBridge）真正生成，静态段
     保持 1x 直通（noise_mask=0，Pass-2 自动 0 步）；
  ② 只对 mask 命中的高运动窗口做局部裁切重绘（Crop → 2 步蒸馏采样 → Merge），
     避免整段重绘的 token 爆炸；
  ③ 可选的空间档位按**标量倍率**在 latent 上放大（不改用户画布朝向）；
  ④ 解码后按 hold_map 还原回精确的原始 24fps 帧序列（时长/帧数不变）。

本模块只做「段内就地修」：每段采样完成后立刻在处理链内修复，不落地成片再整片修。
对外只暴露三个入口：
  - `apply(...)`        段尾就地修复（膨胀 → 裁切重绘 → 空间放大）
  - `apply_hold_map()`  任一 VAE 解码点把膨胀时钟收回原始 24fps
  - `available()`       本机是否装好了时序放大节点包

依赖：custom_nodes/Minimax-H3-Temporal-Latent-Upscaler（可选安装，缺失时由
渲染档在开工前直接报错，不做静默降级）。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys

LOG = logging.getLogger("BSAI.H3.TemporalUpscale")

# ---------------------------------------------------------------- 档位默认值
# 全部为「插件内部代码默认值」，不读启动脚本、不读环境变量（口径只由插件自身提供）。
# v2.255 (2026-12-25): 时序权重档位链 —— 官方从 3.0.0 起推荐 **V3**。
# V2（DeGhostTemporalBridge 单档）在 40–120px 帧间大位移（打斗/甩镜/挥臂）上
# 仍会残留拖影 + 边缘毛刺；V3 加了 MotionWarpTemporalResampler（逐像素光流对齐）、
# fp32 宽场 DeGhost 桥（±64px）与 C16MotionRefiner（ch16..23 侧头），正是这一类
# 伪影的对症项。本档优先 V3，缺文件时**明确回退** V2（打印日志，不静默降级）。
CHECKPOINT_CHAIN = (
    "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
    "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
    "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
)

DEFAULTS = {
    # 时序重采样权重：默认 V3 De-Smear（MotionWarp + 宽场 DeGhost + C16 侧头）；
    # 本机缺 V3 文件时由 resolve_checkpoint() 回退 V2 并打印原因。
    "checkpoint": CHECKPOINT_CHAIN[0],
    # 运动模式：按块自适应 1x/2x/3x/4x，平均膨胀上限 2.40（教程 02 生产档同款）
    "motion_mode": "auto_adaptive_4x (1x/2x/3x/4x)",
    # 空间档位：纯标量倍率。0.5MP(960x544) 一采 → 2.0x = 1920x1088
    "spatial_scale": 2.0,
    # 空间放大器：TaoMate-RefVSR（必须显式写名，auto 会挑到 LBH 3D conv）
    "spatial_checkpoint": "h3_temporal_models/TaoMate-RefVSR-upsampler.safetensors",
    # Pass-2 蒸馏调度（教程 02 生产档：distilled_2step = [0.80, 0.42, 0.0]）
    "pass2_scheduler": "distilled_2step",
    "pass2_sampler": "euler",
    # 裁切窗口左右各带 1 个完整块作为过渡手柄（教程 02 同款）
    "handle_blocks": 1,
    # 空间放大时的轻度锐化补偿（官方 02 生产档：1 步取 0.08；2 步 polish 取 0.12–0.16）
    "latent_sharpen": 0.14,
    # 每段 Pass-2 重绘消耗的额外 NFE（仅用于日志口径）
    "pass2_steps": 2,
    # v2.255: Pass-3 空间放大后的**标量重绘**（官方 02/05 的 Pass 3 Schedule）。
    # 关键：只做 latent 空间放大、不做重绘，等于把 6 步一采的低频 latent 硬拉 2.0x
    # —— 出来就是「整体发糊 + 放大器边缘毛刺」。
    # v2.256: 默认从 1 步提到 **2 步**（官方 tooltip 的 HD quality 档
    # distilled_2step_polish = [0.65, 0.32, 0.0]）。1 步只能压掉放大器毛刺，
    # 压不掉 RefVSR 在 1088p「画」出来的蜡感纹理；2 步才真正用 DiT 重建细节。
    "pass3_enable": True,
    "pass3_scheduler": "distilled_2step_polish",
    "pass3_steps": 2,
    # Pass-3 窗口左右各带几块过渡手柄（1 = 官方；2 = 重绘覆盖面更大、静态区更干净）
    "pass3_handle_blocks": 2,
    # v2.256: 重绘范围。full = **全幅**标量重绘（官方 02 口径：整段 latent 在 σ0.65 起
    # 重绘，只把段头锁行原样保留），静态区/背景/近景皮肤也会被 DiT 重建，不再留
    # 放大器蜡感；window = 只重绘高运动窗口（老口径，速度快但静态区仍是放大器纹理）。
    "pass3_scope": "full",
    # 段头保护行数（token）。0 = 自动（取 Pass-2 裁切 t0，缺省 15；
    # extender 会把真实 head_lock_rows 透传进来覆盖）
    "pass3_protect_tokens": 0,
    # 全幅重绘的 token 上限：2.0x 后 token 数是 4 倍，24GB 卡上超过 15 万必 abort 进程
    # （真机两次实测），超限自动走 0.5MP 前置安全档。
    "pass3_full_max_tokens": 150000,
    # ---- v2.260 HD 坍缩档（混合档）----
    # 病根：膨胀后 1088p 全幅 = 422K tokens（24GB 卡已两次 abort，OOM 捕不到），
    # 所以 1088p 永远是 RefVSR「画」出来的细节 = 蜡感/毛刺，与参考成片的
    # 「真 1088p 采样」差一个数量级的信息量。
    # 破法：先把膨胀 latent 按 VAE 自己的 (T-2)//5*17+5 时钟**收回 24fps 网格**
    # （87 行，保留 Pass-2 的消拖影内容），再 2.0x 放大，然后在 1088p 上**真采样**
    # 2~3 步（87 行 × 34 × 60 = 177K tokens，与 Pass-2 实测 112K/66s 同量级），
    # 最后用恒等 hold_map 直出 294 帧 24fps。
    # 失败/显存不够 → 一步不动退回原来的 0.5MP 安全档（不降级、不崩进程）。
    "hd_collapse_enable": True,
    "hd_collapse_scheduler": "distilled_3step",
    "hd_collapse_max_tokens": 190000,
    # v2.261 真渲实测（2026-12-26 00:48:16，183503 tokens）：
    # free=11.64GB 时首个前向直接 abort（process exit code 3），9GB 这条线
    # 只是「放得下模型」，不是「放得下 183K 序列的工作区」。084 期同尺寸
    # （87 行 × 68×120）能跑，差的就是 RefVSR(1.3GB)+时序放大器(0.66GB)
    # 还驻留在卡上这 ~2GB 余量 —— 所以门槛抬到 13.5GB，并在采样前主动
    # 把放大器权重让位（下面 free_memory 目标 = 门槛 + 0.6GB）。
    "hd_collapse_min_free_gb": 13.5,
    # v2.262：采样网格自动降档的实测安全线。
    # 真机证据：Pass-2 = 112,953 tokens 在 free 6~9GB 稳定 66s/it；
    # HD 2.0x = 183,503 tokens 在 free 11.66GB 仍然 abort。
    # 于是把「真采样网格」的上限定在 11.5 万 tokens，2.0x 装不下就沿
    # 1.55 / 1.5 / 1.45 / 1.4 / 1.35 下探（294 帧的 clip → 1.55x = 104,052）。
    "hd_collapse_safe_tokens": 115000,
    # 降档网格（≤11.5 万 tokens）不需要 13.5GB，沿用 Pass-2 那条低显存线。
    "hd_collapse_min_free_reduced_gb": 8.0,
    # v2.263 窗口化重绘（对齐教程 Crop / Merge Motion Window）：
    # 0 = 自动（按安全线推，294 帧 / 1088p 下自动得 52 行/窗，约 106K tokens）；
    # 窗间重叠行数做线性融合，段头锁只在首窗置 0。
    "hd_collapse_window_rows": 0,
    "hd_collapse_window_overlap": 17,
}

# 一采画布（面积目标，沿用用户画布比例 —— 不做绝对横版注入）
FIRST_PASS_MEGAPIXELS = 0.5

_PACK_DIR_CANDIDATES = ("Minimax-H3-Temporal-Latent-Upscaler",)
_PACK_MODNAME = "bsai_h3_temporal_pack"
_PACK = None
_PACK_ERR = None


# ---------------------------------------------------------------- 节点包装载
def _candidate_dirs():
    """枚举时序放大节点包可能所在目录（junction / 符号链接都能命中）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    roots = []
    try:
        import folder_paths  # noqa: WPS433 (运行时才可用)

        for p in folder_paths.get_folder_paths("custom_nodes") or []:
            roots.append(p)
    except Exception:
        pass
    roots.append(os.path.dirname(here))  # 与本插件同级的 custom_nodes
    out = []
    for root in roots:
        for name in _PACK_DIR_CANDIDATES:
            d = os.path.join(root, name)
            if os.path.isfile(os.path.join(d, "__init__.py")) and d not in out:
                out.append(d)
    return out


def _reuse_loaded_pack():
    """启动时 ComfyUI 可能已经导入过该包（名字随目录名而定），优先复用。

    注意（v2.219 真渲踩坑）：这里遍历的是**整个** sys.modules，其中有些节点包
    （如 ComfyUI-SeedVR2_VideoUpscaler）用模块级 __getattr__ 做惰性加载，一旦
    属性不存在就 raise ImportError。所以必须 ① 先按 __file__ 过滤到候选目录、
    ② hasattr 一律包在 try/except 里 —— 否则只是"找一下自己有没有装"就会把
    整条渲染链打断（报 `ImportError: _C_flashattention unavailable`）。
    """
    dirs = set(os.path.normcase(d) for d in _candidate_dirs())
    for name, mod in list(sys.modules.items()):
        try:
            if mod is None:
                continue
            f = getattr(mod, "__file__", None)
            if not f:
                continue
            if os.path.normcase(os.path.dirname(os.path.abspath(f))) not in dirs:
                continue
            if not hasattr(mod, "MiniMaxH3TemporalUpscaler"):
                continue
        except Exception:
            continue
        return mod
    return None


def load_pack(force: bool = False):
    """装载时序放大节点包（幂等，失败缓存原因）。返回模块或 None。"""
    global _PACK, _PACK_ERR
    if _PACK is not None and not force:
        return _PACK
    if _PACK_ERR is not None and not force:
        return None
    mod = _reuse_loaded_pack()
    if mod is not None:
        _PACK = mod
        return _PACK
    for d in _candidate_dirs():
        try:
            spec = importlib.util.spec_from_file_location(
                _PACK_MODNAME,
                os.path.join(d, "__init__.py"),
                submodule_search_locations=[d],
            )
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[_PACK_MODNAME] = mod
            spec.loader.exec_module(mod)
            if not hasattr(mod, "MiniMaxH3TemporalUpscaler"):
                raise RuntimeError("已加载但缺少 MiniMaxH3TemporalUpscaler")
            _PACK = mod
            LOG.info("[Temporal4x] 时序放大节点包已装载: %s", d)
            return _PACK
        except Exception as e:  # pragma: no cover - 依赖本机环境
            sys.modules.pop(_PACK_MODNAME, None)
            _PACK_ERR = f"{d}: {type(e).__name__}: {e}"
            LOG.warning("[Temporal4x] 装载失败 %s", _PACK_ERR)
    if _PACK_ERR is None:
        _PACK_ERR = "未找到 custom_nodes/Minimax-H3-Temporal-Latent-Upscaler"
    return None


def available() -> bool:
    return load_pack() is not None


def unavailable_reason() -> str:
    load_pack()
    return _PACK_ERR or ""


# ---------------------------------------------------------------- 模型目录自愈
# v2.254 (2026-12-25): 时段权重目录 `h3_temporal_models` 的**位置自愈**。
#
# 现场问题（5090 笔记本 kano 整合包，2026-12-25）：这份 659MB 的 De-Smear V2 权重
# 落在模型库的**下一层**——`models/latent_upscale_models/h3_temporal_models/…`，
# 而节点包只把文件夹名注册在 `models/h3_temporal_models`，于是开工前校验直接
# FileNotFoundError，时序4x 档永远起不来（用户只能手工建联接）。
#
# 升级插件就该直接能跑：这里在 preflight 之前，按**已注册的模型路径**找一遍同名
# 子目录（含 latent_upscale_models 下、以及 extra_model_paths 里的任意根），
# 命中就把该目录追加注册给 h3_temporal_models。全程只读 folder_paths 的根，
# 不写死盘符、不读写启动脚本与环境变量、不复制权重。
_TEMPORAL_FOLDER = "h3_temporal_models"
_SPATIAL_FOLDER = "latent_upscale_models"
_HEAL_STATE = {"done": False, "added": [], "why": ""}


def _fp():
    """拿 folder_paths（只在 ComfyUI 运行时存在）。"""
    try:
        import folder_paths  # noqa: WPS433
        return folder_paths
    except Exception:
        return None


def _registered_temporal_dirs():
    fp = _fp()
    if fp is None:
        return []
    try:
        return [os.path.abspath(p) for p in (fp.get_folder_paths(_TEMPORAL_FOLDER) or [])]
    except Exception:
        return []


def temporal_candidate_dirs():
    """枚举可能放着 h3_temporal_models 的目录（全部从 folder_paths 的根派生）。"""
    fp = _fp()
    out = []

    def _add(path):
        try:
            p = os.path.abspath(str(path))
        except Exception:
            return
        if os.path.isdir(p) and p not in out:
            out.append(p)

    # 1) 已经注册给 h3_temporal_models 的路径（标准安装形态）
    for p in _registered_temporal_dirs():
        _add(p)
    if fp is None:
        return out
    # 2) latent_upscale_models 各基目录下的 h3_temporal_models 子目录（本机这种形态）
    try:
        for base in fp.get_folder_paths(_SPATIAL_FOLDER) or []:
            _add(os.path.join(base, _TEMPORAL_FOLDER))
    except Exception:
        pass
    # 3) models_dir 直下的 latent_upscale_models/h3_temporal_models
    try:
        _add(os.path.join(fp.models_dir, _SPATIAL_FOLDER, _TEMPORAL_FOLDER))
        # 4) models_dir 直下的 h3_temporal_models（注册表还没建时的兜底）
        _add(os.path.join(fp.models_dir, _TEMPORAL_FOLDER))
    except Exception:
        pass
    # 5) 其他任意已注册文件夹基目录里的同名子目录（extra_model_paths 自定义根）
    try:
        for key, val in (fp.folder_names_and_paths or {}).items():
            bases = val[0] if isinstance(val, (tuple, list)) and val else []
            for base in list(bases)[:8]:
                _add(os.path.join(str(base), _TEMPORAL_FOLDER))
    except Exception:
        pass
    return out


def ensure_temporal_folder(force: bool = False):
    """确保 h3_temporal_models 至少注册了一个真实存在的目录。

    返回被追加注册的目录列表（已自愈过则为空）。只注册一次，避免每段重复追加。
    """
    if _HEAL_STATE["done"] and not force:
        return list(_HEAL_STATE["added"])
    fp = _fp()
    if fp is None:
        _HEAL_STATE.update(done=True, added=[], why="folder_paths 不可用")
        return []
    have = _registered_temporal_dirs()
    cands = temporal_candidate_dirs()
    added = []
    for d in cands:
        if any(os.path.normcase(d) == os.path.normcase(h) for h in have):
            continue
        try:
            fp.add_model_folder_path(_TEMPORAL_FOLDER, d)
            added.append(d)
        except Exception as e:  # pragma: no cover - 依赖本机环境
            _HEAL_STATE["why"] = f"{type(e).__name__}: {e}"
    _HEAL_STATE.update(done=True, added=added)
    if added:
        print(f"[BSAI H3 Temporal4x] 模型目录自愈: h3_temporal_models 追加注册 {len(added)} 个位置 "
              f"({', '.join(os.path.basename(os.path.dirname(d)) + '/' + os.path.basename(d) for d in added)})",
              flush=True)
    return added


def _local_temporal_file(name):
    """在候选目录里直接找文件（不走 folder_paths 缓存，folder_paths 不可用时也能兜底）。"""
    for d in temporal_candidate_dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return ""


def resolve_checkpoint(prefer=None):
    """按 V3→V2→V1 解析实际存在的时序权重。

    返回 (name, path, is_fallback)。prefer 指定的名字排最前（面板/配置显式选择优先）；
    一个都找不到时返回 (prefer 或链首, "", False)，由调用方报错。
    """
    order = list(CHECKPOINT_CHAIN)
    if prefer:
        p = str(prefer).strip()
        if p:
            order = [p] + [x for x in order if x != p]
    for i, name in enumerate(order):
        path = _local_temporal_file(name)
        if path:
            return name, path, i > 0
    return (order[0] if order else ""), "", False


def preflight():
    """开工前校验：节点包 + 时序权重 + 空间放大器都能真正解析到文件。

    返回 (ok, reason)。渲染档在派发时先调本函数 —— 缺件就当场报错，
    绝不让一次几十段的长跑在段尾才失败（也不做静默降级）。
    """
    pack = load_pack()
    if pack is None:
        return False, "缺少节点包 custom_nodes/Minimax-H3-Temporal-Latent-Upscaler: " + (unavailable_reason() or "")

    # v2.254: 先把 h3_temporal_models 的位置自愈一遍（权重落在 latent_upscale_models
    # 下一层、或 extra_model_paths 自定义根里，都靠这一步接上），再解析权重。
    ensure_temporal_folder()
    # v2.255: 先按 V3→V2→V1 链解析实际权重（本机只有 V2 时明确打印回退原因）
    name, _resolved_path, _fell_back = resolve_checkpoint(DEFAULTS["checkpoint"])
    if _fell_back:
        print(f"[BSAI H3 Temporal4x] 时序权重回退: 首选 {DEFAULTS['checkpoint']} 不在本机, "
              f"改用 {name}（要 V3 特效请把 V3 权重放进 models/{_SPATIAL_FOLDER}/{_TEMPORAL_FOLDER}/ "
              f"或 models/{_TEMPORAL_FOLDER}/）", flush=True)
    t_path = ""
    try:
        t_path = pack._resolve_folder_file(pack.TEMPORAL_MODELS, name) or ""
    except Exception as e:
        t_path = _local_temporal_file(name)
        if not t_path:
            cands = temporal_candidate_dirs()
            return False, (f"时序权重解析失败 models/{pack.TEMPORAL_MODELS}/{name}: "
                           f"{type(e).__name__}: {e}；已扫描 {len(cands)} 个候选位置"
                           + (f"（{', '.join(cands)}）" if cands else "")
                           + f"，需要该文件就位：models/{pack.TEMPORAL_MODELS}/ 或 "
                           f"models/{_SPATIAL_FOLDER}/{pack.TEMPORAL_MODELS}/")
    if not t_path or not os.path.isfile(t_path):
        t_path = _local_temporal_file(name)
    if not t_path or not os.path.isfile(t_path):
        return False, (f"时序权重不存在: models/{pack.TEMPORAL_MODELS}/{name}"
                       f"（也查过 models/{_SPATIAL_FOLDER}/{pack.TEMPORAL_MODELS}/）")
    try:
        s_path, s_name = pack._resolve_spatial_checkpoint(DEFAULTS["spatial_checkpoint"])
    except Exception as e:
        s_path, s_name = "", ""
        try:
            # v2.254: 空间放大器的默认值写成 "h3_temporal_models/<file>"，若本机把两份
            # 权重都放在 h3_temporal_models 里，就从刚自愈的目录里按文件名兜一次。
            s_path = pack._resolve_folder_file(pack.SPATIAL_MODELS, DEFAULTS["spatial_checkpoint"]) or ""
        except Exception:
            s_path = ""
        if not s_path:
            base = os.path.basename(str(DEFAULTS["spatial_checkpoint"]).replace("\\", "/"))
            for d in temporal_candidate_dirs():
                p = os.path.join(d, base)
                if os.path.isfile(p):
                    s_path, s_name = p, base
                    break
        if not s_path:
            return False, (f"空间放大器解析失败 models/{pack.SPATIAL_MODELS}/"
                           f"{DEFAULTS['spatial_checkpoint']}: {type(e).__name__}: {e}")
    if not s_path or not os.path.isfile(s_path):
        return False, f"空间放大器不存在: {DEFAULTS['spatial_checkpoint']}"
    try:
        if not pack._is_h3_spatial_upscaler(s_path):
            return False, f"空间放大器不是纯 H3 24 通道空间放大器: {s_name or s_path}"
    except Exception as e:
        return False, f"空间放大器校验失败 {s_name or s_path}: {type(e).__name__}: {e}"
    print(
        f"[BSAI H3 Temporal4x] 开工前校验 OK: 时序={os.path.basename(t_path)} "
        f"空间={os.path.basename(s_path)} 一采 {FIRST_PASS_MEGAPIXELS}MP -> "
        f"{DEFAULTS['spatial_scale']}x", flush=True,
    )
    return True, ""


# ---------------------------------------------------------------- 小工具
def _args(res):
    """io.NodeOutput -> tuple(args)。"""
    a = getattr(res, "args", None)
    if a is not None:
        return tuple(a)
    if isinstance(res, (tuple, list)):
        return tuple(res)
    return (res,)


def _split_av(samples):
    """NestedTensor/tensor -> (video, audio|None)。"""
    try:
        import comfy.nested_tensor as _nt

        if isinstance(samples, _nt.NestedTensor):
            parts = list(samples.unbind())
            if len(parts) >= 2:
                return parts[0], parts[1]
            if parts:
                return parts[0], None
    except Exception:
        pass
    if isinstance(samples, dict):
        return samples.get("samples"), None
    return samples, None


def _rewrap(samples, audio):
    """把 video 成员与指定 audio 成员重新打包成同型 latent。"""
    try:
        import comfy.nested_tensor as _nt

        if isinstance(samples, _nt.NestedTensor):
            vid, _aud = _split_av(samples)
            if audio is not None:
                return _nt.NestedTensor((vid, audio))
            return _nt.NestedTensor((vid,))
    except Exception:
        pass
    if isinstance(samples, dict) and audio is not None:
        out = dict(samples)
        out["samples"] = _rewrap(samples.get("samples"), audio)
        return out
    return samples


# ---------------------------------------------------------------- hold_map
def hold_starts(hold_map_json):
    """hold_map JSON -> 原始帧在膨胀解码序列里的起始下标列表。"""
    if not hold_map_json:
        return None
    try:
        data = json.loads(hold_map_json) if isinstance(hold_map_json, str) else hold_map_json
        holds = [max(1, int(h)) for h in (data.get("holds") or [])]
    except Exception:
        return None
    if not holds:
        return None
    starts = [0]
    acc = 0
    for h in holds[:-1]:
        acc += h
        starts.append(acc)
    return starts, sum(holds)


# --------------------------------------------- 跨段锚帧（guide）越界治理 v2.229
_GUIDE_IDX_KEY = "resolved_frame_index"


def frame_to_row(s, T):
    """膨胀时钟的**帧号** -> 该帧所在的 **latent 行号**（与节点包同一口径）。

    口径来自节点包自己用的 ``source_world_len``::

        frames = 5 + 17 * ((T - 2) // 5)

    即 H3 VAE 是**因果**时间压缩：头 2 行给出前 5 帧，之后每 5 行给出 17 帧
    （87 行 -> 294 帧、207 行 -> 702 帧，本机实测对得上）。反解就在这个网格上做。

    v2.260 用于 HD 坍缩档：把膨胀 latent（207 行）收回 24fps 网格（87 行）时，
    必须按这张换算表取行，错一行整段会抖。
    """
    try:
        T = int(T)
        s = int(max(0, int(s)))
        if T <= 0:
            return 0
        if s < 5:
            return 0 if s < 2 else 1
        g = (s - 5) // 17
        o = (s - 5) % 17
        return min(2 + 5 * g + min(4, (o * 5) // 17), T - 1)
    except Exception:
        return 0


def source_world_len(video):
    """与节点包 MiniMaxH3TemporalUpscaler 同口径的**源段**帧数：(T-2)//5*17+5。

    包里 world_len 就是用它来判 guide 锚帧是否越界的（97 token -> 328 帧）。
    """
    if video is None:
        return 0
    try:
        t = int(video.shape[2])
    except Exception:
        return 0
    return max(0, (t - 2) // 5 * 17 + 5)


def _is_audio_only_guide(kf):
    """只带 audio_latent 的锚帧 = 跨段声音参考（H3-Motion-Context 的 voice 锚）。"""
    if not isinstance(kf, dict) or "audio_latent" not in kf:
        return False
    return not any(k in kf for k in ("latent", "image", "images", "frame"))


def split_out_of_range_guides(conditioning, world_src):
    """把节点包 remap 会拒绝的锚帧从 conditioning 里摘出来（不改传入对象）。

    节点包只接受 ``0 <= floor(resolved_frame_index) < world_len``，而工厂链路上有
    两类**合法**越界，第 2 段起必然踩到：

    * 负值 = 跨段声音参考（`ComfyUI-H3-Motion-Context` 的 voice 锚，
      ``resolved_frame_index = -voice_steps / FRAME_RESCALE``，只带 ``audio_latent``）。
      实测 clip2 为 ``-1.8``（-9 个音频步 / 5）→ 包直接抛
      ``H3 guide frame -1.8 is outside the 328-frame source clip.``，整段退回原始 latent。
    * ``>= world_src`` = 上游按自己口径算出的末帧锚。

    返回 ``(kept, negatives, clamped)``：

    * ``kept``      —— 送进节点包的 conditioning（越界项已摘除 / 已夹到段界）
    * ``negatives`` —— ``[(cell_idx, keyframe)]``，膨胀完成后按膨胀率重锚回膨胀时钟
    * ``clamped``   —— 被夹过的 ``(原值, 新值)``，仅用于打日志
    """
    kept, negatives, clamped = [], [], []
    for ci, cell in enumerate(conditioning or []):
        try:
            emb, meta = cell
        except Exception:
            kept.append(cell)
            continue
        kfs = (meta or {}).get("minimax_keyframes")
        if not kfs:
            kept.append(cell)
            continue
        new_kfs = []
        for kf in kfs:
            f = kf.get(_GUIDE_IDX_KEY) if isinstance(kf, dict) else None
            if f is None:
                new_kfs.append(kf)
                continue
            try:
                fv = float(f)
            except Exception:
                new_kfs.append(kf)
                continue
            if fv < 0:
                if _is_audio_only_guide(kf):
                    negatives.append((ci, kf))
                else:
                    new_kfs.append({**kf, _GUIDE_IDX_KEY: 0})
                    clamped.append((fv, 0))
                continue
            if world_src > 0 and fv >= world_src:
                new_kfs.append({**kf, _GUIDE_IDX_KEY: float(world_src - 1)})
                clamped.append((fv, world_src - 1))
                continue
            new_kfs.append(kf)
        new_meta = dict(meta or {})
        new_meta["minimax_keyframes"] = new_kfs
        kept.append((emb, new_meta))
    return kept, negatives, clamped


def restore_negative_guides(conditioning, negatives, pre_scale):
    """把声音参考锚按膨胀率重锚回膨胀时钟（负原帧位 -> 负的膨胀帧位）。"""
    if not negatives:
        return conditioning
    out = list(conditioning or [])
    for ci, kf in negatives:
        if not (0 <= ci < len(out)):
            continue
        try:
            emb, meta = out[ci]
        except Exception:
            continue
        new_meta = dict(meta or {})
        new_kf = dict(kf)
        new_kf[_GUIDE_IDX_KEY] = float(kf[_GUIDE_IDX_KEY]) * float(pre_scale)
        new_meta["minimax_keyframes"] = list(new_meta.get("minimax_keyframes") or []) + [new_kf]
        out[ci] = (emb, new_meta)
    return out


def apply_hold_map(video, hold_map_json, tag: str = ""):
    """把膨胀时钟的解码结果收回原始 24fps 帧序列（取每组的首帧）。

    支持 4D [T,H,W,C] 与 5D [B,C,T,H,W]。

    H3 的 VAE 解码会把 latent 时间轴按 17k+5 网格补齐尾部 pad 块，所以解出的
    帧数通常 **大于** hold_map 的 sum(holds)（多出来的是尾部 pad 帧，位置在最后）。
    这里按插件 MiniMaxH3TemporalVAEDecode 的同一口径处理：
      · 帧数 >= 最后一组首帧下标+1 → 取 starts 各帧，尾部 pad 直接丢弃；
      · 帧数不足 → 只告警不裁（调用方随后会因帧数不符自行报错）。
    """
    info = hold_starts(hold_map_json)
    if info is None or video is None:
        return video
    starts, total = info
    if video.dim() == 5:
        n = int(video.shape[2])
    elif video.dim() == 4:
        n = int(video.shape[0])
    else:
        return video
    need = int(starts[-1]) + 1
    if n < need:
        LOG.warning(
            "[Temporal4x]%s 解码帧数 %d < hold_map 需要 %d，跳过时序还原",
            (" " + tag) if tag else "", n, need,
        )
        print(
            f"[BSAI H3 Temporal4x]{(' ' + tag) if tag else ''} ⚠️ 解码 {n} 帧不足 "
            f"hold_map 需要的 {need} 帧，本段不做时序还原", flush=True,
        )
        return video
    if n > int(total):
        LOG.info(
            "[Temporal4x]%s 丢弃尾部 pad 帧 %d 帧 (解码 %d -> 保留 %d)",
            (" " + tag) if tag else "", n - int(total), n, len(starts),
        )
    idx = None
    try:
        import torch as _t

        idx = _t.as_tensor(starts, dtype=_t.long, device=video.device)
    except Exception:
        return video
    if video.dim() == 5:
        return video.index_select(2, idx)
    return video.index_select(0, idx)


# ---------------------------------------------------------------- 段内就地修复
def apply(
    samples,
    conditioning,
    model,
    sample_fn,
    seed=0,
    checkpoint=None,
    motion_mode=None,
    spatial_scale=None,
    spatial_checkpoint=None,
    pass2_scheduler=None,
    pass2_sampler=None,
    handle_blocks=None,
    latent_sharpen=None,
    pass3_enable=None,
    pass3_scheduler=None,
    pass3_scope=None,
    pass3_protect_tokens=None,
    tag="",
):
    """段尾就地时序修复 + 空间放大。

    参数
    ----
    samples : 本段一采（及用户手动二采，若开）产出的最终 latent（NestedTensor）
    conditioning : 与该 latent 对应的 H3 conditioning
    model : 采样模型（Pass-2 蒸馏采样 + 调度器都要用）
    sample_fn : (cropped_latent_dict, conditioning, sigmas) -> sampled_samples
                由 extender 注入（必须与工厂主采样同一条 guider/sampler 口径）
    seed : Pass-2 采样种子

    返回 dict：{"samples", "hold_map", "world_len", "dilated_frames", "report"}
    失败返回 None（调用方保留原 latent）。
    """
    pack = load_pack()
    if pack is None:
        raise RuntimeError(
            "[Temporal4x] 缺少时序放大节点包 custom_nodes/Minimax-H3-Temporal-Latent-Upscaler："
            + (unavailable_reason() or "")
        )

    cfg = dict(DEFAULTS)
    for k, v in (
        ("checkpoint", checkpoint),
        ("motion_mode", motion_mode),
        ("spatial_scale", spatial_scale),
        ("spatial_checkpoint", spatial_checkpoint),
        ("pass2_scheduler", pass2_scheduler),
        ("pass2_sampler", pass2_sampler),
        ("handle_blocks", handle_blocks),
        ("latent_sharpen", latent_sharpen),
        ("pass3_enable", pass3_enable),
        ("pass3_scheduler", pass3_scheduler),
        ("pass3_scope", pass3_scope),
        ("pass3_protect_tokens", pass3_protect_tokens),
    ):
        if v is not None:
            cfg[k] = v

    # v2.255: 权重按 V3→V2→V1 解析（面板显式选择优先），回退必留日志
    _ck_name, _ck_path, _ck_fell = resolve_checkpoint(cfg["checkpoint"])
    if _ck_fell:
        _ck_path = _ck_path or _local_temporal_file(_ck_name)
    if _ck_path:
        cfg["checkpoint"] = _ck_name

    _video0, _audio0 = _split_av(samples)
    if _video0 is None or _video0.dim() != 5:
        LOG.warning("[Temporal4x]%s latent 形状不支持时序放大: %s", tag, type(samples))
        return None

    # v2.219 真渲踩坑: 节点包的 _video()/_audio() 只认 ComfyUI LATENT **字典**
    # （samples["samples"]），而工厂在这个钩子上拿到的是裸 NestedTensor。
    # 直接传裸 NestedTensor 会走到 NestedTensor.__getitem__("samples") ->
    # `IndexError: too many indices for tensor of dimension 5`。这里入口处统一
    # 包一层字典，出口处再按调用方原本的类型还原，两边契约都不破。
    _in_is_dict = isinstance(samples, dict)
    _samples_dict = samples if _in_is_dict else {"samples": samples}

    def _log(msg):
        print(f"[BSAI H3 Temporal4x]{(' ' + tag) if tag else ''} {msg}", flush=True)

    _t0_shape = tuple(_video0.shape)
    _log(f"进入段内时序修复: latent={_t0_shape} mode={cfg['motion_mode']} "
         f"spatial={cfg['spatial_scale']}x 权重={cfg['checkpoint']}"
         + (f"（回退：首选 {_ck_name} 不可用）" if _ck_fell else ""))

    # v2.229: 节点包的锚帧 remap 只认 0..world_src-1，跨段声音参考锚（负值）会让
    # 整段时序修复失败（第 2 段起必现）。进包前摘出来，膨胀完成后按膨胀率重锚回去。
    _world_src = source_world_len(_video0)
    _cond_dil, _neg_guides, _clamped_guides = split_out_of_range_guides(conditioning, _world_src)
    if _neg_guides:
        _log(f"锚帧治理: 摘出跨段声音参考锚 "
             f"{[round(float(k.get(_GUIDE_IDX_KEY)), 2) for _, k in _neg_guides]} "
             f"(节点包只认 0..{max(0, _world_src - 1)})，膨胀后按膨胀率重锚")
    if _clamped_guides:
        _log(f"锚帧治理: 越界锚帧夹到段界 "
             f"{[(round(float(_a), 2), round(float(_b), 2)) for _a, _b in _clamped_guides]}")

    # ---- Pass-2a: 高运动段沿时间轴膨胀（纯时序，spatial 1.0）
    try:
        res = pack.MiniMaxH3TemporalUpscaler.execute(
            samples=_samples_dict,
            conditioning=_cond_dil,
            checkpoint=cfg["checkpoint"],
            motion_mode=cfg["motion_mode"],
            spatial_scale=1.0,
            spatial_checkpoint="auto",
            manual_ranges="",
            four_x_method="auto",
            latent_sharpen=0.0,
        )
        dil, cond_d, hold_json, world_len, report, _guide = (_args(res) + (None,) * 6)[:6]
    except Exception as e:
        LOG.exception("[Temporal4x] 时序膨胀失败")
        _log(f"❌ 时序膨胀失败，本段保留原始 latent: {type(e).__name__}: {e}")
        return None

    if dil is None:
        _log("❌ 时序膨胀未返回 latent，本段保留原始 latent")
        return None

    info = hold_starts(hold_json)
    if info is None:
        _log("⚠️ 未取得 hold_map，本段保留原始 latent")
        return None
    _starts, _dilated = info
    # v2.255: 膨胀阶段产出的运动 mask（Pass-3 窗口重绘要用；Merge 之后会丢）
    _mask_dil = dil.get("noise_mask") if isinstance(dil, dict) else None
    _vid_d, _ = _split_av(dil)
    _t_dil = int(_vid_d.shape[2]) if _vid_d is not None else -1
    # v2.219 真渲踩坑 #4: 节点包的 world_len 是**膨胀后**世界长度(full_2x 时 158),
    # 不是原始帧数。原始帧数恒等于 hold_map 的组数 len(starts)。早前拿 world_len
    # 当原始帧数比较, full_2x 下 158<=158 成立 -> 明明膨胀了却"跳过 Pass-2 重绘",
    # 消拖影等于白做。这里统一以 len(starts) 为原始帧数。
    _world_out = len(_starts)
    _log(
        f"膨胀完成: 原始 {_world_out} 帧 -> 膨胀 {_dilated} 帧 (pack world_len={world_len}) "
        f"latent_t {_t0_shape[2]}->{_t_dil} "
        f"平均膨胀={(_dilated / float(max(1, _world_out))):.2f}x"
    )
    if isinstance(report, str) and report.strip():
        for _line in report.strip().splitlines()[:8]:
            _log(f"  · {_line.strip()}")

    # v2.229: 声音参考锚回到膨胀时钟（负原帧位 × 帧 0 的膨胀率）。
    # 注意 hold_starts() 给的是**逐原始帧**的起始下标（starts[0] 恒为 0），所以帧 0
    # 的膨胀率是 starts[1]-starts[0]，不是 starts[0]（写成 starts[0] 会把锚压到 0）。
    _pre_scale = float(_starts[1] - _starts[0]) if len(_starts) > 1 else 1.0
    _cond_p2 = restore_negative_guides(cond_d, _neg_guides, _pre_scale)
    if _neg_guides:
        _log(f"声音参考锚已重锚到膨胀时钟: "
             f"{[round(float(k.get(_GUIDE_IDX_KEY)), 2) for _ci, k in _neg_guides]} "
             f"(x{_pre_scale:g})")

    # ---- Pass-2b: 只重绘高运动窗口（Crop → 2 步蒸馏采样 → Merge）
    if _dilated <= _world_out:
        _log("全段静态（无膨胀窗口），跳过 Pass-2 重绘")
    else:
        try:
            _c = _args(
                pack.MiniMaxH3CropMotionWindow.execute(
                    samples=dil, conditioning=cond_d, handle_blocks=int(cfg["handle_blocks"])
                )
            )
            cropped, cropped_cond, plan_json, _cg = (_c + (None,) * 4)[:4]
            _plan = {}
            try:
                _plan = json.loads(plan_json) if isinstance(plan_json, str) else (plan_json or {})
            except Exception:
                _plan = {}
            if not _plan.get("cropped", False):
                # v2.219 真渲踩坑 #5: 整段都在膨胀(full_2x / 高运动满屏)时, 插件给的是
                # cropped=False + reason=full_span —— 它的意思是"不用裁, 直接在整段膨胀
                # latent 上跑蒸馏重绘", 不是"不用画"。早前直接跳过, 插入 token 就只剩
                # bridge 生成值, 拖影修复力度大打折扣。这里补上整段重绘分支。
                if str(_plan.get("reason") or "") == "full_span":
                    _log(f"整段膨胀（full_span）→ 在整段 latent 上跑 "
                         f"{int(cfg['pass2_steps'])} 步蒸馏重绘")
                    _sig_res = pack.MiniMaxH3UpscaleSchedule.execute(
                        model=model,
                        samples=dil,
                        scheduler=str(cfg["pass2_scheduler"]),
                        skip_if_unmasked=True,
                    )
                    _sigmas = _args(_sig_res)[0] if _args(_sig_res) else None
                    if _sigmas is None or int(getattr(_sigmas, "numel", lambda: 0)()) < 2:
                        _log("⚠️ Pass-2 调度为空（mask 全零），跳过重绘")
                    else:
                        # v2.229: 优先带声音参考锚（与普通档同口径）；若带锚采样报错，
                        # 退回不带锚的 cond_d 重试一次 —— 宁可不带锚也要修掉拖影。
                        try:
                            _sampled = sample_fn(dil, _cond_p2, _sigmas, int(seed))
                        except Exception as _e_anchor:
                            if (not _neg_guides) or _cond_p2 is cond_d:
                                raise
                            _log(f"⚠️ 带声音锚的 Pass-2 采样失败"
                                 f"({type(_e_anchor).__name__}: {_e_anchor})，"
                                 f"改用去锚 conditioning 重试")
                            _sampled = sample_fn(dil, cond_d, _sigmas, int(seed))
                        _full = dil if isinstance(dil, dict) else {"samples": dil}
                        _nr = dict(_full)
                        if isinstance(_sampled, dict):
                            _nr["samples"] = _sampled.get("samples", _sampled)
                        else:
                            _nr["samples"] = _sampled
                        _nr.pop("noise_mask", None)
                        dil = _nr
                        _log("Pass-2 整段重绘完成")
                else:
                    _log(f"无需裁切重绘（{_plan.get('reason', 'unmasked')}）")
            else:
                _cv, _ = _split_av(cropped)
                _log(
                    f"裁切窗口 tokens[{_plan.get('t0')}:{_plan.get('t1')}]/"
                    f"{_plan.get('t_full')} → 采样 latent_t={int(_cv.shape[2]) if _cv is not None else -1}"
                )
                _sig_res = pack.MiniMaxH3UpscaleSchedule.execute(
                    model=model,
                    samples=cropped,
                    scheduler=str(cfg["pass2_scheduler"]),
                    skip_if_unmasked=True,
                )
                _sigmas = _args(_sig_res)[0] if _args(_sig_res) else None
                if _sigmas is None or int(getattr(_sigmas, "numel", lambda: 0)()) < 2:
                    _log("⚠️ Pass-2 调度为空（mask 全零），跳过重绘")
                else:
                    _sampled = sample_fn(cropped, cropped_cond, _sigmas, int(seed))
                    _m = _args(
                        pack.MiniMaxH3MergeMotionWindow.execute(
                            full_samples=dil,
                            sampled_crop={"samples": _sampled},
                            stitch_plan=plan_json,
                        )
                    )
                    if _m and isinstance(_m[0], dict) and _m[0].get("samples") is not None:
                        dil = _m[0]
                        _log("Pass-2 重绘回贴完成")
                    else:
                        _log("⚠️ Merge 未返回 latent，保留膨胀结果（未重绘）")
        except Exception as e:
            LOG.exception("[Temporal4x] Pass-2 裁切重绘失败")
            _log(f"⚠️ Pass-2 重绘失败，保留膨胀结果（可出片，拖影修复力度下降）: "
                 f"{type(e).__name__}: {e}")

    # ---- Pass-3: 标量空间放大（不改画布朝向）
    _sp = float(cfg["spatial_scale"] or 1.0)
    _sp_done = False
    # v2.255: Pass-2 的 Merge 会把 noise_mask 摘掉（节点包 out.pop），空间档也会把它
    # 写成全零 —— 两种情况下 Pass-3 窗口重绘都没靶子。这里用膨胀阶段的原 mask
    # （_mask_dil）补回来，放大后按新几何最近邻重铺，token 活性完全不变。
    if _mask_dil is not None and isinstance(dil, dict) and dil.get("noise_mask") is None:
        dil = dict(dil)
        dil["noise_mask"] = _mask_dil
    _mask_pre = None
    if isinstance(dil, dict):
        _mask_pre = dil.get("noise_mask")
    # v2.258: 留一份 0.5MP 网格引用 —— 1088p 全幅放不下时，改在原始网格上重绘再放大
    # （时间/空间坐标都不变，几何零风险；dil 后面是重新赋值不是就地修改，引用即可）
    _dil_pre3 = dil if (_sp > 1.0 and isinstance(dil, dict)) else None

    # ---- v2.260 HD 坍缩档：把膨胀 latent 收回 24fps 网格 → 2.0x → **1088p 真采样**
    # 为什么这么绕：膨胀后 1088p 是 207 行（422K tokens），24GB 卡两次 abort；
    # 收回 24fps 网格后只有 87 行（177K tokens），落在 Pass-2 实测可行区间，
    # 于是 1088p 的高频由 DiT **真采样**给出（对齐参考成片的路子），
    # 而不是靠 RefVSR 在放大时画出来（那才是蜡感/毛刺的根）。
    # 消拖影不丢：收回的行来自 Pass-2 已经重绘过的膨胀 latent。
    # 任何一步不成就原样退回本档原来的 0.5MP 安全档，不 abort、不降级几何。
    _hd_done = False
    if (bool(cfg.get("hd_collapse_enable", True)) and _sp > 1.0
            and _dilated > _world_out and _t_dil > 0 and _t0_shape[2] > 0):
        try:
            import torch as _th

            _nt_h = getattr(pack, "NestedTensor", None)
            if _nt_h is None:
                from comfy.nested_tensor import NestedTensor as _nt_h  # type: ignore

            def _plain(_x):
                """dict / NestedTensor → (video 普通张量, audio|None)。

                v2.260 真渲坑 #1（00:22:17）：`_split_av()` 对 **dict** 入参只回
                `samples.get("samples")`，也就是**原样返回 NestedTensor**，没有
                unbind —— 直接 `.index_select()` 会抛
                `AttributeError: 'NestedTensor' object has no attribute 'index_select'`。
                这里一律先拆成普通张量再动手。
                """
                _r = _x.get("samples") if isinstance(_x, dict) else _x
                if getattr(_r, "is_nested", False):
                    _ps = list(_r.unbind())
                    return _ps[0], (_ps[1] if len(_ps) > 1 else None)
                return _r, None

            _ratio = float(_dilated) / float(max(1, _world_out))
            # v2.337（2027-01-01 真机 01:27 成片取证）：帧号映射必须按**真实 hold_map 反查**，
            # 不能用「全局平均膨胀率」。
            # 真机这轮自适应检测只把第 9 个块 3x 膨胀（per-block dilations=[1×8,3,1×6]），
            # 全段 243→277 帧 = 平均 x1.14；但膨胀是**局部**的：块 8 之前的世界帧在膨胀流里
            # 仍是 1:1，块 8 之后整体后移 34 帧。旧写法用 round(世界帧 × 1.14) 取行，
            # 于是块 8 之后每帧都被后移最多约 30 帧内容（≈1.2s），整段取到的是**别的时刻**，
            # 表现为：单帧亮度爆闪（f51 +45.9 / f170 +49.2 / f153 +41.9 …）、人物数量与
            # 构图忽变、凭空多出背景人影。改成用 hold_starts() 的逐帧起点精确取行：
            # 未被膨胀的帧 _starts[f] == f（与旧口径完全一致），被膨胀的帧才真正对齐。
            _hold_idx = None
            try:
                if _starts and _dilated > 0 and len(_starts) >= _world_out:
                    _hold_idx = [int(_x) for _x in _starts]
            except Exception:  # noqa: BLE001
                _hold_idx = None
            _rows = []
            _mism = 0
            for _j in range(int(_t0_shape[2])):
                if _j <= 0:
                    _f = 0
                elif _j == 1:
                    _f = 2
                else:
                    # 行 j 在**组内**的起始帧：每组 5 行 = 17 帧（组内每行 +17/5 帧）
                    _f = 5 + 17 * ((_j - 2) // 5) + int(round(17 * ((_j - 2) % 5) / 5))
                _f = int(max(0, min(_world_out - 1, int(round(_f)))))
                if _hold_idx is not None and _f < len(_hold_idx):
                    _fd = int(_hold_idx[_f])
                else:
                    _fd = int(round(_f * _ratio))
                    _mism += 1
                _rows.append(frame_to_row(int(_fd), int(_t_dil)))
            _log(f"HD 坍缩 取行口径: " + (f"按 hold_map 逐帧反查（{_world_out} 帧 → 膨胀 {_dilated} 帧）"
                                          if _hold_idx is not None else
                                          f"⚠️ 无 hold_map，退全局平均膨胀率 x{_ratio:.2f}（{_mism} 帧）"))

            _vv, _aa = _plain(dil)
            if _vv is None:
                raise RuntimeError("坍缩取行失败（取不到视频成员）")
            _idx = _th.as_tensor(_rows, dtype=_th.long, device=_vv.device)
            _cv = _vv.index_select(2, _idx)
            # 只喂视频成员：包内 _video() 认 (T-2)%5==0，_audio() 认不到就返回 None；
            # 音频不参与放大/重绘，收尾 _rewrap(dil, _audio0) 会把一采原音接回去。
            _col = {"samples": _cv}
            _log(f"HD 坍缩: 膨胀 {int(_t_dil)} 行 → 24fps 网格 {int(_cv.shape[2])} 行"
                 f"（膨胀率 x{_ratio:.2f}；取行首 {_rows[:3]} 尾 {_rows[-2:]}）")

            # ---- v2.262 采样网格自动降档（2026-12-26 真机实测）----
            # 2.0x（68×120）要 177K tokens，本机 abort；而 Pass-2 用 112,953
            # tokens 在 free≈6~9GB 就能跑通 66s/it —— 真正可行的是「11 万量级」，
            # 不是 17 万。所以按「token 落进实测安全区、倍率尽量高」挑网格：
            # 档位原倍率（2.0x）优先，不行沿 1.55/1.5/1.45/1.4/1.35 下探。
            # 采样网格降下来后，最后用 latent 三次插值直接补到 1088p ——
            # 高频由 DiT **真采样**给出，不再让 RefVSR 凭空画 2 倍（那才是蜡感源）。
            _src_h, _src_w = int(_t0_shape[3]), int(_t0_shape[4])
            _tgt_h = max(2, int(round(_src_h * _sp / 2.0)) * 2)
            _tgt_w = max(2, int(round(_src_w * _sp / 2.0)) * 2)
            _rows_n = int(_cv.shape[2])
            _safe_tok = int(cfg.get("hd_collapse_safe_tokens") or 115000)

            def _hw_for(_s):
                _h2 = max(2, int(round(_src_h * float(_s) / 2.0)) * 2)
                _w2 = max(2, int(round(_src_w * float(_s) / 2.0)) * 2)
                return _h2, _w2

            _sc_hd = 0.0
            _h_hd = _w_hd = 0
            _tok_est = 0
            # v2.263 修正（2026-12-26 01:50 真机日志实证）：
            # 判据必须是「能否切出一个 ≥22 行的窗」，不能是「整段 87 行能否塞进安全线」。
            # 旧写法拿 87×2040=177,480 去比 115,000，永远不成立 → 直接抛
            # "HD 坍缩无可行采样网格"，后面的窗口化代码一次都没被执行过，等于白写。
            # 满幅放不下时**优先切窗**（教程 Crop/Merge Motion Window），
            # 只有连最小窗（22 行）都超安全线，才降采样网格倍率。
            _cell_full = max(1, (_hw_for(float(_sp))[0] // 2) * (_hw_for(float(_sp))[1] // 2))
            _cands = [float(_sp)]
            if (_safe_tok // max(1, _cell_full)) < 22:
                _cands += [1.55, 1.5, 1.45, 1.4, 1.35]
            for _s in _cands:
                if _s <= 1.0:
                    continue
                _h2, _w2 = _hw_for(_s)
                _cell_c = max(1, (_h2 // 2) * (_w2 // 2))
                _rows_win = min(_rows_n, _safe_tok // max(1, _cell_c))
                # 窗行数还要能对齐 DiT 的 (T-2)%5==0（22 行已满足），少于 22 行没意义
                if _rows_win < 22:
                    continue
                _sc_hd, _h_hd, _w_hd = float(_s), _h2, _w2
                _tok_est = _rows_win * _cell_c
                break
            if _sc_hd <= 0.0:
                raise RuntimeError(f"HD 坍缩无可行采样网格（rows={_rows_n}）")
            _asp_err = abs((_w_hd / _h_hd) - (_src_w / _src_h)) / (_src_w / _src_h)
            _log(f"HD 坍缩采样网格: {_sc_hd:g}x → latent {_h_hd}×{_w_hd}"
                 f"（每窗约 {_tok_est} tokens ≤ 安全线 {_safe_tok}；"
                 f"宽高比偏差 {_asp_err*100:.2f}%）")

            _uh = _args(pack.MiniMaxH3TemporalUpscaler.execute(
                samples=_col,
                conditioning=_cond_dil,
                checkpoint=cfg["checkpoint"],
                motion_mode="off (spatial only)",
                spatial_scale=_sc_hd,
                spatial_checkpoint=cfg["spatial_checkpoint"],
                latent_sharpen=float(cfg["latent_sharpen"] or 0.0),
            ))
            _ul = _uh[0] if _uh else None
            if _ul is None:
                raise RuntimeError(f"HD 坍缩后 {_sc_hd:g}x 放大未返回 latent")
            _uv, _ua = _plain(_ul)
            _tok_hd = (int(_uv.shape[0]) * int(_uv.shape[2])
                       * max(1, int(_uv.shape[3]) // 2) * max(1, int(_uv.shape[4]) // 2))
            _log(f"HD 坍缩 {_sc_hd:g}x 完成: latent={tuple(_uv.shape)} tokens≈{_tok_hd}")

            _free_hd = -1.0
            _cap_hd = int(cfg.get("hd_collapse_max_tokens") or 190000)
            # v2.263：窗口化之后真正的峰值是「每窗 tokens」，不是整段 tokens。
            # 只要能把窗口夹进安全线，就沿用 Pass-2 已经实证的低显存线 8GB；
            # 只有连最小窗（22 行）都夹不住，才用 13.5GB 那条单遍线。
            _cell_hd = max(1, (int(_uv.shape[3]) // 2) * (int(_uv.shape[4]) // 2))
            _rows_uv = int(_uv.shape[2])
            _rows_win_hd = min(_rows_uv, _safe_tok // max(1, _cell_hd))
            _tok_win = max(0, _rows_win_hd * _cell_hd)
            if _tok_hd <= _safe_tok or _rows_win_hd >= 22:
                _min_hd = float(cfg.get("hd_collapse_min_free_reduced_gb") or 8.0)
            else:
                _min_hd = float(cfg.get("hd_collapse_min_free_gb") or 13.5)
            _free_before = -1.0
            try:
                import gc as _gc1
                import comfy.model_management as _mm1
                _dev1 = _uv.device
                _free_before = float(_mm1.get_free_memory(_dev1)) / (1024 ** 3)
                # v2.261：两个放大器已经出完力（RefVSR 1.3GB + 时序 4x 0.66GB），
                # 但权重仍驻卡 —— 这 ~2GB 正是 084 期跑同尺寸（87 行 × 68×120）
                # 时没占、本档却占着的差额。先丢掉返回包引用，再让 ComfyUI 按
                # 目标显存卸载（它会挑最久没用的卸，必要时连主模型一起让位，
                # 采样时再按需重载）。
                _col = None
                _cv = None
                _uh = None
                _gc1.collect()
                _mm1.soft_empty_cache()
                _mm1.free_memory(int((_min_hd + 0.6) * 1024 ** 3), _dev1)
                _gc1.collect()
                _mm1.soft_empty_cache()
                _free_hd = float(_mm1.get_free_memory(_dev1)) / (1024 ** 3)
                _log(f"HD 坍缩让位: free {_free_before:.2f}GB → {_free_hd:.2f}GB"
                     f"（放大器让位后；门槛 {_min_hd:g}GB）")
                # 让位把**主模型**一起卸了（释放量远超两个放大器）→ 采样时还要
                # 把 12GB 主模型重新装回来，峰值一点没降，只是换个地方 abort。
                # 这种情况按「不可行」处理，走安全档，不拿进程赌。
                if _free_before > 0 and (_free_hd - _free_before) > 9.0:
                    _log(f"⚠️ HD 坍缩让位卸掉了主模型（+{_free_hd - _free_before:.2f}GB），"
                         f"峰值不可控 → 按不可行处理")
                    _free_hd = -1.0
            except Exception as _me1:
                _log(f"⚠️ HD 坍缩让位失败(忽略): {type(_me1).__name__}: {_me1}")
            # 峰值判据（v2.263 修正）：走窗口化时真正的峰值是「每窗 tokens」，
            # 拿整段 177,480 去比 cap 会把本来跑得动的窗口化直接否掉。
            _peak_tok = _tok_win if _rows_win_hd < _rows_uv else _tok_hd
            _log(f"HD 坍缩预算: free={_free_hd:.2f}GB 峰值tokens≈{_peak_tok}"
                 f"（整段 {_tok_hd}；窗 {_rows_win_hd} 行/段 {_rows_uv} 行）"
                 f"（安全线 free>={_min_hd:g}GB 且 tokens<={_cap_hd}）")
            if _free_hd < _min_hd or _peak_tok > _cap_hd:
                _log(f"⚠️ HD 坍缩不可行（free={_free_hd:.2f}GB, 峰值tokens≈{_peak_tok} > {_cap_hd}）"
                     f"→ 不冒险采样，退回本档原安全档")
            else:
                _prot_d = int(cfg.get("pass3_protect_tokens") or 0) or 15
                _prot_hd = max(1, min(int(round(_prot_d / _ratio)), int(_uv.shape[2]) - 1))
                _rows_total = int(_uv.shape[2])
                _cell = max(1, (int(_uv.shape[3]) // 2) * (int(_uv.shape[4]) // 2))
                # ---- v2.263 窗口化重绘（对齐教程 Crop / Merge Motion Window）----
                # 整段满幅 3 步在本机 24GB 上要 177K tokens（实测 abort）；
                # 教程的做法是「按时间窗裁出来重绘、再无缝合并」，窗口 token 小一个量级。
                # 这里按行切窗：每窗 ≤ 安全线（115K），窗间重叠若干行做线性融合，
                # 段头锁只在首窗置 0。任一步失败 → 整体退回安全档，绝不 abort。
                _win = int(cfg.get("hd_collapse_window_rows") or 0)
                if _win <= 0:
                    # 先按安全线取能装下的最大行数，再对齐 DiT 的 (T-2)%5==0，
                    # 最后下行夹住，保证每窗 token 真的不越线（自检抓过一次越线）。
                    _win = _safe_tok // max(1, _cell)
                    _win = 22 + ((max(0, _win - 22)) // 5) * 5
                _win = min(_rows_total, _win)
                while _win * _cell > _safe_tok and _win > 22:
                    _win -= 5
                if (_win - 2) % 5 != 0:
                    _win -= ((_win - 2) % 5)
                _win = max(2, _win)
                _ov = int(cfg.get("hd_collapse_window_overlap") or 17)
                _ov = max(0, min(_ov, _win - 20)) if _win > 24 else 0
                if _win >= _rows_total:
                    _starts = [0]
                else:
                    _starts = []
                    _s0 = 0
                    while _s0 + _win < _rows_total:
                        _starts.append(_s0)
                        _s0 += max(1, _win - _ov)
                    _starts.append(_rows_total - _win)
                    _starts = sorted(set(int(_x) for _x in _starts))
                _log(f"HD 坍缩窗口化: {_rows_total} 行 → {len(_starts)} 窗 × {_win} 行"
                     f"（重叠 {_ov} 行；每窗约 {_win * _cell} tokens，安全线 {_safe_tok}）")

                if _ua is not None:
                    _mka = _th.zeros_like(_ua)
                else:
                    _mka = _th.zeros((int(_uv.shape[0]), 1, _win, 1, 1),
                                     device=_uv.device, dtype=_uv.dtype)

                _sched_list = []
                for _s in (str(cfg.get("hd_collapse_scheduler") or "").strip(),
                           str(cfg.get("pass3_scheduler") or "").strip()):
                    if _s and _s not in _sched_list:
                        _sched_list.append(_s)

                _acc = _th.zeros((1, int(_uv.shape[1]), _rows_total,
                                  int(_uv.shape[3]), int(_uv.shape[4])),
                                 device=_uv.device, dtype=_th.float32)
                _wsum = _th.zeros((1, 1, _rows_total, 1, 1), device=_uv.device, dtype=_th.float32)
                _p3h = ""
                for _i, _st in enumerate(_starts):
                    _se = _st + _win
                    _segv = _uv[:, :, _st:_se]
                    _mk = _th.ones((int(_uv.shape[0]), 1, _win, int(_uv.shape[3]), int(_uv.shape[4])),
                                   device=_uv.device, dtype=_uv.dtype)
                    if _st == 0:
                        _mk[:, :, :min(_prot_hd, _win)] = 0
                    _dh = {
                        "samples": _nt_h((_segv, _ua)) if _ua is not None else _nt_h((_segv,)),
                        "noise_mask": _nt_h((_mk, _mka)),
                    }
                    _sg = None
                    for _s in _sched_list:
                        try:
                            _sr = pack.MiniMaxH3UpscaleSchedule.execute(
                                model=model, samples=_dh, scheduler=_s,
                                total_steps=12, inject=0.42, skip_if_unmasked=True,
                            )
                            _sg = _args(_sr)[0] if _args(_sr) else None
                        except Exception as _se2:
                            _log(f"⚠️ HD 坍缩窗{_i} 调度 {_s} 不可用: {type(_se2).__name__}: {_se2}")
                            _sg = None
                        if _sg is not None and int(getattr(_sg, "numel", lambda: 0)()) >= 2:
                            _p3h = _s
                            break
                        _sg = None
                    if _sg is None:
                        raise RuntimeError(f"HD 坍缩窗{_i} 调度为空（mask 全零/调度器缺失）")
                    # v2.337（2027-01-01）：**所有窗用同一噪声种子**。
                    # 旧写法 `seed + 131 + _i*17` 让每个窗各抽一套随机噪声，两窗在
                    # 17 行重叠带里各自独立重画 → 融合（线性互补，和恒为 1）得到的是
                    # **两个不同画面的平均**：软重影、人物多出来一个、亮度忽明忽暗。
                    # 同种子 + 同条件 → 重叠带两窗抽样几乎一致，融合退化为"同一张图的平均"，
                    # 这才是教程 Crop/Merge Motion Window 的前提（同一世界，只切窗）。
                    _sd_i = int(seed) + 131
                    try:
                        _oh = sample_fn(_dh, _cond_dil, _sg, _sd_i)
                    except Exception as _ea_h:
                        if (not _neg_guides) or _cond_dil is conditioning:
                            raise
                        _log(f"⚠️ HD 坍缩窗{_i} 采样失败({type(_ea_h).__name__})，改用去锚 conditioning 重试")
                        _oh = sample_fn(_dh, _cond_dil, _sg, _sd_i)
                    _rh = dict(_dh)
                    _rh["samples"] = _oh.get("samples", _oh) if isinstance(_oh, dict) else _oh
                    _rh.pop("noise_mask", None)
                    _wv, _wa = _plain(_rh)
                    if _wv is None:
                        raise RuntimeError(f"HD 坍缩窗{_i} 采样未返回视频成员")
                    # 融合权重：按**实际重叠行数**做线性互补（升/降），重叠区和恒为 1
                    _w = _th.ones((_win,), device=_uv.device, dtype=_th.float32)
                    _ovp = (_starts[_i - 1] + _win - _st) if _i > 0 else 0
                    _ovn = (_st + _win - _starts[_i + 1]) if _i < len(_starts) - 1 else 0
                    if _ovp > 0:
                        _w[:_ovp] = _th.linspace(0.0, 1.0, _ovp + 2, device=_uv.device)[1:-1]
                    if _ovn > 0:
                        _w[-_ovn:] = _th.linspace(1.0, 0.0, _ovn + 2, device=_uv.device)[1:-1]
                    # v2.336 (2027-01-01): 设备归一 —— 真机报
                    # `RuntimeError: Expected all tensors to be on the same device,
                    #  but found at least two devices, cuda:0 and cpu!`（本行）。
                    # 采样返回的视频成员可能被 ComfyUI 落在 CPU（partial 解码/换页后
                    # 的 payload 归位），而 _acc/_w 恒在 _uv.device；直接相乘就炸，
                    # 整条 HD 坍缩档被 except 兜住退回安全档（用户看到的就是"没生效"）。
                    # 一律以 _acc 为基准把两边搬齐，不改任何权重口径。
                    _wv_f = _wv.float()
                    if _wv_f.device != _acc.device:
                        _wv_f = _wv_f.to(_acc.device)
                    _wf = _w.to(device=_acc.device, dtype=_th.float32)
                    # 行数一致性：采样可能因尾部裁帧返回比窗短的一段（尾窗尤其常见），
                    # 按较短者累加并打一行日志，避免越界/形状不匹配把整档打回安全档。
                    _use = min(int(_win), int(_wv_f.shape[2]))
                    if _use < int(_win):
                        _log(f"⚠️ HD 坍缩窗{_i}: 采样返回 {int(_wv_f.shape[2])} 行 < 窗 {int(_win)} 行，"
                             f"按 {_use} 行累加（该窗尾部由相邻窗覆盖）")
                    _acc[:, :, _st:_st + _use] += _wv_f[:, :, :_use] * _wf[:_use].view(1, 1, -1, 1, 1)
                    _wsum[:, :, _st:_st + _use] += _wf[:_use].view(1, 1, -1, 1, 1)
                    _log(f"HD 坍缩窗{_i + 1}/{len(_starts)} 完成: 行 {_st}..{_se - 1}（{_p3h}，"
                         f"约 {_win * _cell} tokens）")

                _sv = (_acc / _wsum.clamp_min(1e-6)).to(_uv.dtype)
                _sa = _ua
                # 补格（只有走了降档网格才需要）
                if (int(_sv.shape[3]), int(_sv.shape[4])) != (_tgt_h, _tgt_w):
                    import torch.nn.functional as _F1
                    _sv = _F1.interpolate(
                        _sv.float(),
                        size=(int(_sv.shape[2]), int(_tgt_h), int(_tgt_w)),
                        mode="trilinear", align_corners=False,
                    ).to(_sv.dtype)
                    _log(f"HD 坍缩补格: latent {_h_hd}×{_w_hd} → {_tgt_h}×{_tgt_w}"
                         f"（{_tgt_w * 16}×{_tgt_h * 16} px，三次插值）")
                dil = {"samples": _nt_h((_sv, _sa)) if _sa is not None else _nt_h((_sv,))}
                # 恒等 hold_map：24fps 网格直接出片（294 帧 / 24fps / 1920x1088）
                hold_json = json.dumps({"holds": [1] * int(_world_out)})
                _dilated = int(_world_out)
                _sp_done = True
                _hd_done = True
                _log(f"HD 坍缩档完成: {_p3h} @ {_sc_hd:g}x **真采样网格 × {len(_starts)} 窗** "
                     f"latent={tuple(_sv.shape)}"
                     f"（段头 {_prot_hd} 行保留；恒等 hold_map 直出 {int(_world_out)} 帧 24fps）")
        except Exception as e:
            _hd_done = False
            if type(e).__name__ == "OutOfMemoryError":
                _log(f"⚠️ HD 坍缩档显存不足（{_sp}x @ 24fps 网格），退回本档原安全档")
            else:
                LOG.exception("[Temporal4x] HD 坍缩档失败")
                _log(f"⚠️ HD 坍缩档失败，退回本档原安全档: {type(e).__name__}: {e}")

    if _sp > 1.0 and not _hd_done:
        try:
            _r3 = _args(
                pack.MiniMaxH3TemporalUpscaler.execute(
                    samples=dil,
                    conditioning=cond_d,
                    checkpoint=cfg["checkpoint"],
                    motion_mode="off (spatial only)",
                    spatial_scale=_sp,
                    spatial_checkpoint=cfg["spatial_checkpoint"],
                    latent_sharpen=float(cfg["latent_sharpen"] or 0.0),
                )
            )
            if _r3 and _r3[0] is not None:
                dil = _r3[0]
                _sp_done = True
                _v3, _ = _split_av(dil)
                _log(f"空间放大完成: {_sp}x → latent={tuple(_v3.shape) if _v3 is not None else '?'}")
                # 重铺运动 mask（新 H/W），给 Pass-3 窗口重绘用
                try:
                    if _mask_pre is not None and isinstance(dil, dict):
                        import torch.nn.functional as _F
                        _nt = getattr(pack, "NestedTensor", None)
                        if _nt is None:
                            from comfy.nested_tensor import NestedTensor as _nt  # type: ignore
                        if getattr(_mask_pre, "is_nested", False) and _v3 is not None:
                            _mv, _ma = _mask_pre.unbind()
                            _tg = (int(_v3.shape[2]), int(_v3.shape[3]), int(_v3.shape[4]))
                            if tuple(_mv.shape[2:]) != _tg:
                                _mv = _F.interpolate(_mv.float(), size=_tg, mode="nearest")
                            if _mv.shape[0] != _v3.shape[0]:
                                _mv = _mv.expand(_v3.shape[0], -1, -1, -1, -1)
                            dil["noise_mask"] = _nt((_mv.to(_v3.dtype), _ma.to(_v3.dtype)))
                            _log(f"运动 mask 已重铺到 {_tg}（Pass-3 重绘靶区）")
                except Exception as _mk_err:
                    _log(f"⚠️ 运动 mask 重铺失败，Pass-3 重绘将跳过: {type(_mk_err).__name__}: {_mk_err}")
            else:
                _log("⚠️ 空间放大未返回 latent，保留原分辨率")
        except Exception as e:
            LOG.exception("[Temporal4x] 空间放大失败")
            _log(f"⚠️ 空间放大失败，保留 {_t_dil} 帧原分辨率 latent: {type(e).__name__}: {e}")

    # ---- Pass-3b (v2.255 / v2.256): 空间放大后的**标量重绘**（官方 02/05 的 Pass 3 Schedule）
    # 官方两个参考工作流都不是「只放大」：02 = 2.0x + distilled_1step_polish，
    # 05 = 1.6x TaoMate + taomate_1step。少这一步，2.0x 只是把 6 步一采的低频
    # latent 用 RefVSR 硬拉大一倍 —— 出片必然「整体发糊 + 边缘毛刺/双边」。
    # v2.256: 默认 1 步 → **2 步**（distilled_2step_polish = [0.65,0.32,0.0]，官方
    # tooltip 的 HD quality 档）+ 手柄 1 → 2 块 + 锐化 0.08 → 0.14：
    # 1 步只能压掉放大器毛刺，压不掉 1088p 上的蜡感纹理，2 步才真正用 DiT 重建。
    # 实现口径与 Pass-2 一致（Crop Motion Window → 蒸馏重绘 → Merge）：
    # ① 只重绘运动窗口（静态块/背景原样保留，不会像全幅重绘那样抹平细节）；
    # ② 裁切天然跳过段头锁区（t0 从锁行之后起），不破坏 v2.249 的段间锚点。
    if _sp_done and not _hd_done and bool(cfg.get("pass3_enable", True)):
        _p3 = str(cfg.get("pass3_scheduler") or "").strip()
        if not _p3:
            _log("Pass-3 标量重绘已关闭（pass3_scheduler 为空），仅做空间放大")
        else:
            _done3 = False
            _vd3, _ad3 = _split_av(dil)
            # 段头保护行数：extender 透传的真实 head_lock_rows 优先，其次 Pass-2 裁切 t0
            _prot3 = int(cfg.get("pass3_protect_tokens") or 0)
            if _prot3 <= 0:
                try:
                    _prot3 = int(_plan.get("t0") or 0)
                except Exception:
                    _prot3 = 0
            if _prot3 <= 0:
                _prot3 = 15
            if _vd3 is not None:
                _prot3 = max(0, min(_prot3, int(_vd3.shape[2]) - 1))
            else:
                _prot3 = 0

            def _polish_full(_lat, _prot, _tag=""):
                """全幅 σ 重绘：mask 全 1，仅段头 _prot 行置 0（硬锁锚点，不重绘接缝）。"""
                import torch as _t
                _nt = getattr(pack, "NestedTensor", None)
                if _nt is None:
                    from comfy.nested_tensor import NestedTensor as _nt  # type: ignore
                _v, _a = _split_av(_lat)
                if _v is None:
                    return None
                _mk_v = _t.ones(
                    (int(_v.shape[0]), 1, int(_v.shape[2]), int(_v.shape[3]), int(_v.shape[4])),
                    device=_v.device, dtype=_v.dtype,
                )
                if _prot > 0:
                    _mk_v[:, :, :_prot] = 0
                if _a is not None:
                    _mk_a = _t.zeros_like(_a)
                else:
                    _mk_a = _t.zeros(
                        (int(_v.shape[0]), 1, int(_v.shape[2]), 1, 1),
                        device=_v.device, dtype=_v.dtype,
                    )
                _d = dict(_lat) if isinstance(_lat, dict) else {"samples": _lat}
                _d["noise_mask"] = _nt((_mk_v, _mk_a))
                _sr = pack.MiniMaxH3UpscaleSchedule.execute(
                    model=model, samples=_d, scheduler=_p3,
                    total_steps=12, inject=0.42, skip_if_unmasked=True,
                )
                _sg = _args(_sr)[0] if _args(_sr) else None
                if _sg is None or int(getattr(_sg, "numel", lambda: 0)()) < 2:
                    _log(f"⚠️ Pass-3 调度为空（{_p3}），跳过标量重绘{_tag}")
                    return None
                try:
                    _out = sample_fn(_d, _cond_p2, _sg, int(seed) + 131)
                except Exception as _ea:
                    if (not _neg_guides) or _cond_p2 is cond_d:
                        raise
                    _log(f"⚠️ 带声音锚的 Pass-3 采样失败({type(_ea).__name__})，"
                         f"改用去锚 conditioning 重试{_tag}")
                    _out = sample_fn(_d, cond_d, _sg, int(seed) + 131)
                _r = dict(_d)
                _r["samples"] = _out.get("samples", _out) if isinstance(_out, dict) else _out
                _r.pop("noise_mask", None)
                return _r

            # ---- Pass-3b-1 (v2.256 / v2.258): 1088p **全幅**标量重绘（官方 02 口径）
            # 为什么必须全幅：RefVSR 把 0.5MP latent 拉到 2.0x 是"画"细节，静态区/背景/
            # 近景皮肤都会留蜡感；只重绘运动窗口时，静态镜头一点都修不到。
            # ⚠ v2.258 真机教训（23:07:03）：24GB 卡上 1088p 全幅 ~105K tokens 挤爆时是
            # **进程 abort（Fatal Python error: Aborted）**，不是可捕获异常 —— "先试再回退"
            # 会把整台 ComfyUI 带走。所以改成：先让位 + 量 free，够 9GB 才动手。
            if str(cfg.get("pass3_scope") or "full").strip().lower().startswith("full"):
                _free3gb = -1.0
                try:
                    import gc as _gc0
                    import comfy.model_management as _mm0
                    _dev3 = _vd3.device if _vd3 is not None else "cuda"
                    _gc0.collect()
                    _mm0.soft_empty_cache()
                    _mm0.free_memory(12 * 1024 ** 3, _dev3)
                    _mm0.soft_empty_cache()
                    _free3gb = float(_mm0.get_free_memory(_dev3)) / (1024 ** 3)
                except Exception as _me:
                    _log(f"⚠️ Pass-3 让位失败(忽略): {type(_me).__name__}: {_me}")
                _tok3 = 0
                if _vd3 is not None:
                    _tok3 = (int(_vd3.shape[0]) * int(_vd3.shape[2])
                             * max(1, int(_vd3.shape[3]) // 2) * max(1, int(_vd3.shape[4]) // 2))
                # v2.259 真机第二次 abort（23:22:54）后定死: 2.0x 后 tokens 是 4 倍
                # （207t x 34x60 -> 207t x 68x120 = 422K tokens），24GB 卡上**必然 abort**，
                # OOM 捕不到。所以按 token 数硬闸：只有 <=150K（Pass-2 实测 112K 能跑）
                # 才允许全幅，其余一律走 0.5MP 安全档。
                _tok_cap = int(cfg.get("pass3_full_max_tokens") or 150000)
                _log(f"Pass-3 全幅预算: free={_free3gb:.2f}GB tokens≈{_tok3}"
                     f"（安全线 free>=9GB 且 tokens<={_tok_cap}）")
                if _free3gb < 9.0 or _tok3 > _tok_cap:
                    _log(f"⚠️ 全幅不可行（free={_free3gb:.2f}GB, tokens≈{_tok3} > {_tok_cap}）"
                         f"→ 不冒险采样（会 abort 整个进程），改走 0.5MP 安全档")
                else:
                    try:
                        _r3f = _polish_full(dil, _prot3)
                        if _r3f is not None:
                            dil = _r3f
                            _done3 = True
                            _log(f"Pass-3 全幅标量重绘完成: {_p3}"
                                 f"({int(cfg.get('pass3_steps') or 0)} 步) @ {_sp}x 全幅 "
                                 f"latent={tuple(_vd3.shape)}（段头 {_prot3} 行保持原样）")
                    except Exception as e:
                        if type(e).__name__ == "OutOfMemoryError":
                            _log(f"⚠️ Pass-3 全幅重绘显存不足（{_sp}x 全幅）")
                        else:
                            LOG.exception("[Temporal4x] Pass-3 全幅重绘失败")
                            _log(f"⚠️ Pass-3 全幅重绘失败: {type(e).__name__}: {e}")

            # ---- Pass-3b-1b (v2.258): **0.5MP 前置重绘 + 重新放大**（全幅放不下时的安全档）
            # 几何零变化：仍在一采 0.5MP 网格上重绘（时间/空间坐标都不动），再交给同一个
            # 空间放大器。代价是放大器自己的蜡感只能压住一部分，但不会 abort、不会留缝。
            if (not _done3) and _dil_pre3 is not None and _sp > 1.0:
                try:
                    _r3p = _polish_full(_dil_pre3, _prot3, "（0.5MP 前置）")
                    if _r3p is not None:
                        _r3p2 = _args(
                            pack.MiniMaxH3TemporalUpscaler.execute(
                                samples=_r3p,
                                conditioning=cond_d,
                                checkpoint=cfg["checkpoint"],
                                motion_mode="off (spatial only)",
                                spatial_scale=_sp,
                                spatial_checkpoint=cfg["spatial_checkpoint"],
                                latent_sharpen=float(cfg["latent_sharpen"] or 0.0),
                            )
                        )
                        if _r3p2 and _r3p2[0] is not None:
                            dil = _r3p2[0]
                            _done3 = True
                            _log(f"Pass-3 0.5MP 前置重绘 + 重新放大完成: {_p3}"
                                 f"({int(cfg.get('pass3_steps') or 0)} 步) @ {_sp}x（安全档，几何不变）")
                        else:
                            _log("⚠️ Pass-3 0.5MP 前置重绘后重新放大未返回 latent")
                except Exception as e:
                    _log(f"⚠️ Pass-3 0.5MP 前置重绘失败: {type(e).__name__}: {e}")

            # ---- Pass-3b-2: 只重绘高运动窗口（pass3_scope=window，或上面都没成时兜底）
            if not _done3:
                try:
                    _c3 = _args(
                        pack.MiniMaxH3CropMotionWindow.execute(
                            samples=dil,
                            conditioning=cond_d,
                            handle_blocks=int(cfg.get("pass3_handle_blocks", cfg["handle_blocks"])),
                        )
                    )
                    _cr3, _cr3_cond, _plan3_json, _cg3 = (_c3 + (None,) * 4)[:4]
                    _plan3 = {}
                    try:
                        _plan3 = json.loads(_plan3_json) if isinstance(_plan3_json, str) else (_plan3_json or {})
                    except Exception:
                        _plan3 = {}
                    if not _plan3.get("cropped", False):
                        _log(f"Pass-3 无需窗口重绘（{_plan3.get('reason', 'unmasked')}），保留纯放大结果")
                    else:
                        _sig3_res = pack.MiniMaxH3UpscaleSchedule.execute(
                            model=model,
                            samples=_cr3,
                            scheduler=_p3,
                            total_steps=12,
                            inject=0.42,
                            skip_if_unmasked=True,
                        )
                        _sig3 = _args(_sig3_res)[0] if _args(_sig3_res) else None
                        if _sig3 is None or int(getattr(_sig3, "numel", lambda: 0)()) < 2:
                            _log(f"⚠️ Pass-3 调度为空（{_p3}），跳过标量重绘")
                        else:
                            try:
                                _s3 = sample_fn(_cr3, _cr3_cond, _sig3, int(seed) + 131)
                            except Exception as _e_anchor3:
                                if (not _neg_guides) or _cond_p2 is cond_d:
                                    raise
                                _log(f"⚠️ 带声音锚的 Pass-3 采样失败({type(_e_anchor3).__name__})，"
                                     f"改用去锚 conditioning 重试")
                                _s3 = sample_fn(_cr3, cond_d, _sig3, int(seed) + 131)
                            _m3 = _args(
                                pack.MiniMaxH3MergeMotionWindow.execute(
                                    full_samples=dil,
                                    sampled_crop={"samples": _s3},
                                    stitch_plan=_plan3_json,
                                )
                            )
                            if _m3 and isinstance(_m3[0], dict) and _m3[0].get("samples") is not None:
                                dil = _m3[0]
                                _log(f"Pass-3 窗口标量重绘完成: {_p3}"
                                     f"({int(cfg.get('pass3_steps') or 0)} 步) @ {_sp}x "
                                     f"tokens[{_plan3.get('t0')}:{_plan3.get('t1')}]"
                                     f"/手柄 {int(cfg.get('pass3_handle_blocks', 1))} 块")
                            else:
                                _log("⚠️ Pass-3 Merge 未返回 latent，保留纯放大结果")
                except Exception as e:
                    if type(e).__name__ == "OutOfMemoryError":
                        _log(f"⚠️ Pass-3 窗口重绘显存不足（{_sp}x），本段保留纯放大结果；"
                             f"要根治请把 spatial_scale 降到 1.6 或改用 distilled_1step_polish")
                    else:
                        LOG.exception("[Temporal4x] Pass-3 窗口重绘失败")
                        _log(f"⚠️ Pass-3 窗口重绘失败（保留纯放大结果）: {type(e).__name__}: {e}")

    # ---- 收尾：音频成员换回一采原样（音频不参与重绘，解码必须留在原始时钟）
    try:
        final = _rewrap(dil, _audio0)
        if isinstance(final, dict):
            final.pop("noise_mask", None)
            if not _in_is_dict and final.get("samples") is not None:
                # 调用方给的是裸 NestedTensor —— 原样还回去, 后续 v1.74b 链对齐等
                # 代码按裸 latent 处理, 不能中途换类型。
                final = final["samples"]
    except Exception as e:
        _log(f"⚠️ 音频成员还原失败: {type(e).__name__}: {e}")
        final = dil

    return {
        "samples": final,
        "hold_map": hold_json,
        "world_len": int(_world_out),
        "dilated_frames": int(_dilated),
        "report": report if isinstance(report, str) else "",
    }


