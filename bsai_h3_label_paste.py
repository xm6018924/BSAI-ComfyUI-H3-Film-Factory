# -*- coding: utf-8 -*-
"""v2.315 标签透视贴片（管线内，非事后修）。

做什么：把「参考产品图」里那份真字（WINONA / ESTEE LAUDER 的印刷字、瓶盖金属、
瓶身渐变配色）按 SAM3 逐帧主体掩膜做透视贴回画面，再回灌与画面同强度的胶片颗粒，
让产品区的字是真字、颜色是真色，而不是模型编出来的近似笔画。

为什么这么贴：
- 参考图是白底产品渲染，轮廓干净，可直接取出产品剪影与四角极端点；
- 画面侧用档61 的 SAM3 主体掩膜（真机 243/243 帧稳定），同样提四角极端点；
- 两组四角做透视变换 → 贴片能跟上缩放、平移和轻微倾斜，不需要手工标点；
- 参考图按「长宽比最接近谁」自动匹配，不依赖 @图N 的槽位顺序。

安全阀（任何一条不过就跳过该帧，宁可不贴也不贴错）：
1. 掩膜面积占画面 1%~70%；
2. 掩膜四角围成的四边形非退化（最短边 > 24px）；
3. 参考图与画面轮廓长宽比 |log 比| < 0.5；
4. 贴片只贴剪影内缩后的内核，边缘与手指交界处一律留给原片。
"""

import os
import numpy as np
import torch

DEFAULTS = {
    # 1 = 开；0 = 关（关掉即完全不碰画面）
    "label_paste_enable": 0,
    # v2.323: 不再有 label_paste_refs（硬编码产品图名）这一项。
    # 用户口径：不要写死产品，资产库里给了哪几张参考图，卡片就按脚本的 @图K 用哪几张。
    # 贴回强度（1.0 = 完全用参考图像素；0.85 保留一点原片光影）
    "label_paste_strength": 0.88,
    # 剪影内缩比例（贴片内核，避免盖住手指与轮廓过渡带）
    "label_paste_inset": 0.07,
    # 回灌颗粒强度（相对画面自身高频 σ）
    "label_paste_grain": 0.45,
    # 参考图与画面轮廓长宽比允许的最大偏差（|log 比|）
    "label_paste_max_aspect_err": 0.5,
    # 至少要有这么大比例的帧能贴，否则整条放弃（避免半条有字半条没字）
    "label_paste_min_cover": 0.2,
    # 画面产品主色与参考图主色的 Lab 距离上限（ΔE）：超过就认为不是这支瓶
    "label_paste_max_de": 26.0,
    # ---- v2.328 标签面板贴片（只贴标签那一块板，不贴整支瓶）----
    # 1 = 面板模式（默认）；0 = 旧整瓶剪影模式
    "label_paste_panel_mode": 1,
    # 1 = 墨层模式（默认，只搬参考图上的笔画，不搬底板材质）；0 = 整块面板
    "label_paste_ink_mode": 1,
    # 标签面板在「参考图剪影四角」内的归一化范围 (u0, v0, u1, v1)
    # u 横向、v 纵向；0~1 覆盖整个剪影，所以 0.03~0.97 / 0.14~0.95 是瓶身中段的标签带
    "label_paste_panel": (0.03, 0.14, 0.97, 0.95),
    # 面板模式贴回强度（面板要把模型画的伪字彻底盖住，比整瓶模式更高）
    "label_paste_panel_strength": 0.96,
    # 1 = 贴之前先把原片面板区的中值滤波压掉伪字（去鬼影）
    "label_paste_deghost": 1,
    # 去鬼影中值核（相对面板高度；0.022×面板高 ≈ 450px 面板 → 11px 核，正好吃掉笔画）
    "label_paste_deghost_k": 0.022,
    # 墨层 α 增益（参考图字迹缩到画面尺寸后会变淡，1.6~1.8 让真字立起来）
    "label_paste_ink_gain": 1.7,
    # 去鬼影高斯 σ（旧口径，保留兼容）
    "label_paste_deghost_sigma": 0.014,
    # 四角时间轴 EMA（越大越稳；0.8 ≈ 每帧只走 20%，抑制逐帧抖动/呼吸）
    "label_paste_smooth": 0.75,
    # ---- 段首产品卡（取代掩膜贴片，默认走这条）----
    # 1 = 每个脚本时间段开头，用参考图整瓶（真实文字像素）铺进画面
    "label_card_enable": 1,
    # 每个时间段开头放多少秒的产品卡
    "label_card_seconds": 1.3,
    # 产品卡进/出的交叉淡化时长（秒）
    "label_card_fade": 0.18,
    # 参考图整瓶占画面高度的比例
    "label_card_height": 0.94,
    # 卡片期间缓推幅度（0.06 = 推近 6%）
    "label_card_zoom": 0.06,
    # 末态放大到几倍「整瓶帧高」：2.0 ≈ 从整瓶推到标签特写（产量受参考图分辨率约束）
    "label_card_max_scale": 2.0,
}

_TAG = "[H3 LabelPaste]"


def _log(msg):
    print(f"{_TAG} {msg}", flush=True)


_SEEN = set()


def _log_once(msg):
    """同一条提示整次渲染只打一次，避免 243 帧刷屏。"""
    if msg in _SEEN:
        return
    _SEEN.add(msg)
    _log(msg)


# ---------------------------------------------------------------- 参考图
_REF_CACHE = {}


def _imread_unicode(path):
    import cv2
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def _ref_mask(img_rgb, alpha_ch=None):
    """参考图去底：优先用自带 alpha；否则从四边洪泛掉近白背景。"""
    import cv2
    h, w = img_rgb.shape[:2]
    if alpha_ch is not None and float(alpha_ch.max()) <= 1.0 + 1e-6 and float(alpha_ch.min()) < 0.99:
        return (alpha_ch > 0.5).astype(np.uint8)
    if alpha_ch is not None and float(alpha_ch.min()) < 254:
        return (alpha_ch > 128).astype(np.uint8)
    hsv = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    s, v = hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bgish = (((s < 45) & (v > 195)) | (v > 246)).astype(np.uint8)
    # 从四边洪泛，只有连到边上的浅色区才算背景（避免把产品上的白字吃掉）
    ff = bgish.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(x, 0) for x in range(0, w, 7)] + [(x, h - 1) for x in range(0, w, 7)] + \
            [(0, y) for y in range(0, h, 7)] + [(w - 1, y) for y in range(0, h, 7)]
    for sx, sy in seeds:
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask, (sx, sy), 2)
    bg = (ff == 2).astype(np.uint8)
    prod = (1 - bg).astype(np.uint8)
    prod = cv2.morphologyEx(prod, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    prod = cv2.morphologyEx(prod, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return prod


def _asset_image_path(name):
    """资产库里的文件名 → 实际图片路径（`input\\bsai_assets\\images\\<名字>`）。"""
    base = os.path.basename(str(name).replace("\\", "/").split("/")[-1])
    if not base:
        return None
    cand = os.path.join(_comfy_root(), "input", "bsai_assets", "images", base)
    return cand if os.path.isfile(cand) else None


def _load_refs_from_assets(cfg):
    """按**用户资产清单原样**取参考图，返回 (files, refs)。

    v2.323（用户口径：不要写死产品，用户输入什么参考图就用什么）：
    删掉了原 `_resolve_ref_path` 的"按文件名主干挑真图"——那套逻辑把
    「精华液 / 精华霜」这类产品名写死在代码里，资产一改名就静默跳到别的图。
    现在只认 `ref_files`（资产库节点里的文件名列表，次序即 @图1..@图N），
    逐个到 `input\\bsai_assets\\images\\` 下按原名取；取不到的槽位留 None（该段跳过）。
    """
    files = [os.path.basename(str(x).replace("\\", "/").split("/")[-1])
             for x in (cfg.get("ref_files") or [])]
    refs = [None] * len(files)
    picked = []
    for k, nm in enumerate(files):
        p = _asset_image_path(nm)
        if not p:
            continue
        r = _load_ref(p)
        if r is not None:
            refs[k] = r
            picked.append(f"@图{k + 1}={nm}")
    if picked:
        _log_once("参考图按资产清单取用: " + ", ".join(picked))
    return files, refs


def _load_ref(path):
    """读参考产品图：去白底取剪影 + 四角极端点 + 长宽比。结果缓存。"""
    key = os.path.abspath(path)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    import cv2
    img = _imread_unicode(path)
    if img is None:
        _REF_CACHE[key] = None
        return None
    alpha_ch = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha_ch = img[:, :, 3].astype(np.float32) / 255.0
        img = img[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = _ref_mask(img, alpha_ch)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        _REF_CACHE[key] = None
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (lab == idx).astype(np.uint8)
    quad, aspect = _quad(mask)
    if quad is None:
        _REF_CACHE[key] = None
        return None
    # 预缩到长边 ≤ 720，压住逐帧透视的开销；四角按同比例缩放
    H0, W0 = mask.shape[:2]
    sc = min(1.0, 720.0 / max(H0, W0))
    if sc < 1.0:
        nw, nh = max(8, int(round(W0 * sc))), max(8, int(round(H0 * sc)))
        rgb_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        quad_s = quad * np.array([nw / W0, nh / H0], np.float32)
    else:
        rgb_s, mask_s, quad_s = img, mask.astype(np.float32), quad
    rgba = np.dstack([rgb_s, np.clip(mask_s, 0.0, 1.0)]).astype(np.float32)
    # 参考图主色（Lab 均值，只用剪影内核，避开边缘白边）
    core = cv2.erode((mask_s > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8))
    if core.sum() < 32:
        core = (mask_s > 0.5).astype(np.uint8)
    lab = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB)
    lab_mean = lab[core > 0].mean(axis=0) if core.any() else np.array([128, 128, 128], np.float32)
    ref = {"rgba": rgba, "quad": quad_s, "aspect": aspect, "path": key,
           "lab": np.asarray(lab_mean, np.float32)}
    _REF_CACHE[key] = ref
    return ref


def _quad(mask):
    """从二值剪影取有序四角（左上/右上/右下/左下）与长宽比。退化返回 (None, 0)。"""
    ys, xs = np.nonzero(mask)
    if xs.size < 64:
        return None, 0.0
    sx, sy = xs.astype(np.float32), ys.astype(np.float32)
    # 用 0.5%/99.5% 分位压制毛刺
    sum_ = sx + sy
    dif_ = sx - sy
    def pick(arr, large=True):
        v = np.percentile(arr, 99.5 if large else 0.5)
        i = int(np.argmax(arr) if large else np.argmin(arr))
        return np.array([sx[i], sy[i]], np.float32)
    tl = pick(sum_, False)
    br = pick(sum_, True)
    tr = pick(dif_, True)
    bl = pick(dif_, False)
    quad = np.stack([tl, tr, br, bl]).astype(np.float32)
    w = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    h = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    if w < 8 or h < 8:
        return None, 0.0
    return quad, float(h / max(w, 1e-6))


def _kernel_from_alpha(alpha, inset):
    """剪影内核：腐蚀 + 羽化，让贴片边缘与手指/轮廓过渡带交给原片。

    腐蚀半径按「这块贴片自身的尺寸」算，不能按整幅画面算——按整幅算在
    544 高的片子上会腐掉 38px、羽化 sigma 19，把 200px 宽的标签核做成
    0.4 的半透明鬼影。
    """
    import cv2
    a = (alpha > 0.5).astype(np.uint8)
    ys, xs = np.nonzero(a)
    if xs.size < 16:
        return np.zeros_like(alpha, np.float32)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    k = max(3, int(round(min(bw, bh) * float(inset))))
    if k % 2 == 0:
        k += 1
    k = min(k, max(3, min(bw, bh) // 3 * 2 + 1))
    core = cv2.erode(a, np.ones((k, k), np.uint8))
    return cv2.GaussianBlur(core.astype(np.float32), (0, 0), max(0.8, k * 0.35))


# ---------------------------------------------------------------- 贴片
def _frame_quad(mask, w, h):
    q, aspect = _quad(mask)
    if q is None:
        return None, 0.0
    return q, aspect


# ---------------------------------------------------------------- 标签面板（v2.328）
def _bilin(quad, u, v):
    """四角双线性取点：quad = 左上/右上/右下/左下，u 横向 0~1，v 纵向 0~1。"""
    tl, tr, br, bl = [np.asarray(p, np.float32) for p in quad]
    u, v = np.float32(u), np.float32(v)
    top = tl * (1.0 - u) + tr * u
    bot = bl * (1.0 - u) + br * u
    return (top * (1.0 - v) + bot * v).astype(np.float32)


def _panel_quad(quad, uv):
    u0, v0, u1, v1 = [float(x) for x in uv]
    return np.stack([_bilin(quad, u0, v0), _bilin(quad, u1, v0),
                     _bilin(quad, u1, v1), _bilin(quad, u0, v1)]).astype(np.float32)


_PANEL_CACHE = {}


def _ref_panel(ref, uv):
    """从参考图里抠出「标签那一块板」：{rgb, alpha, quad(裁切图里的局部坐标)}。

    v2.328：只贴标签面板，不再把整支瓶剪影硬套到模型画的瓶上——整瓶贴只要瓶型
    差一点就是"拉扁 + 双层字"，这是早前贴片翻车的真因。面板跟着被跟踪的瓶身走，
    同一组归一化比例（v0~v1 的中段）落到哪支瓶都还是标签位置。
    """
    import cv2
    key = (ref["path"], tuple(float(x) for x in uv),
           int(ref["rgba"].shape[0]), int(ref["rgba"].shape[1]))
    if key in _PANEL_CACHE:
        return _PANEL_CACHE[key]
    q = _panel_quad(ref["quad"], uv)
    H, W = ref["rgba"].shape[:2]
    x0 = max(0, int(np.floor(float(q[:, 0].min()))) - 2)
    y0 = max(0, int(np.floor(float(q[:, 1].min()))) - 2)
    x1 = min(W, int(np.ceil(float(q[:, 0].max()))) + 2)
    y1 = min(H, int(np.ceil(float(q[:, 1].max()))) + 2)
    if x1 - x0 < 12 or y1 - y0 < 12:
        _PANEL_CACHE[key] = None
        return None
    crop = ref["rgba"][y0:y1, x0:x1]
    ql = q - np.array([x0, y0], np.float32)
    m = np.zeros(crop.shape[:2], np.float32)
    cv2.fillPoly(m, [np.round(ql).astype(np.int32)], 1.0)
    mask = m * np.clip(crop[:, :, 3], 0.0, 1.0)
    rgb = np.ascontiguousarray(crop[:, :, :3], np.float32)
    out = {"rgb": rgb, "alpha": mask.astype(np.float32), "quad": ql,
           "region": m.astype(np.float32),
           "ink": (_ink_alpha(rgb) * mask).astype(np.float32)}
    _PANEL_CACHE[key] = out
    return out


def _ink_alpha(rgb):
    """从参考图面板里抽出"印刷字墨层"：局部中值背景差 = 笔画像素。

    为什么用中值背景：瓶身的黑底渐变、金属高光都是低频，茶笔画是 3~8px 的高频；
    先取大核中值当"没有字的底板"，再取亮度残差的绝对值，就只剩笔画。
    """
    import cv2
    lab = cv2.cvtColor((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    h, w = L.shape[:2]
    k = int(0.06 * max(h, w))
    k = max(9, min(41, k | 1))
    bg = cv2.medianBlur(L, k).astype(np.float32)
    d = np.abs(L.astype(np.float32) - bg)
    p = float(np.percentile(d, 99.0))
    if p < 5.0:
        return np.zeros(L.shape, np.float32)
    a = np.clip((d - 0.35 * p) / (0.65 * p + 1e-3), 0.0, 1.0)
    a = cv2.GaussianBlur(a, (0, 0), 0.7)
    return a.astype(np.float32)


def _color_match(src, dst, sel):
    """把 src 的颜色统计对齐到 dst（robust：中位数 + IQR）。sel 为 bool 掩膜。"""
    if sel.sum() < 64:
        return src
    out = src.copy()
    for c in range(3):
        a = src[:, :, c][sel]
        b = dst[:, :, c][sel]
        ma, mb = np.median(a), np.median(b)
        qa = np.percentile(a, 75) - np.percentile(a, 25) + 1e-4
        qb = np.percentile(b, 75) - np.percentile(b, 25) + 1e-4
        out[:, :, c] = (src[:, :, c] - ma) * (qb / qa) + mb
    return out


def _grain(region, frame_region, amount):
    """给贴片区回灌与画面同量级的高频噪声。"""
    hp = frame_region - _blur(frame_region, 1.0)
    sigma = float(np.std(hp)) * amount
    if sigma <= 0:
        return region
    noise = np.random.normal(0.0, sigma, region.shape).astype(np.float32)
    return region + noise


def _blur(img, s):
    import cv2
    return cv2.GaussianBlur(img, (0, 0), s)


def _sharpen(img, amount):
    """轻度 USM：推到标签特写时补回一点锐度。"""
    import cv2
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img + (img - blur) * float(amount), 0.0, 1.0)


def _time_ref_plan(prompt_text, ref_files=None, refs=None):
    """脚本里「N-M秒：…@图K…」→ [(t0, t1, 参考图下标)]；-1 = 该段不铺卡。

    v2.323（用户口径：不要写死产品）：只按用户自己写的 **@图K 位置**取图，不按产品名匹配。
    规则（纯位置，不含任何产品名）：
      · 段内只有一个 @图K 且不是槽 1 → 用那张（单产品特写段）；
      · 段内有多个不同 @图K → 用"除段内第一个之外的**最大**槽位"（首个 @图K 通常是
        被拍的人，例如"柳香如@图1右手托起@图2精华液瓶"，产品是 @图2）；
      · 段内只有 @图1（纯人物镜）→ 不铺卡。
    """
    import re
    if not prompt_text:
        return None
    segs = []
    pat = re.compile(r'(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*秒\s*[：:]')
    for m in pat.finditer(prompt_text):
        t0, t1 = float(m.group(1)), float(m.group(2))
        line_end = prompt_text.find("\n", m.end())
        tail = prompt_text[m.end(): line_end if line_end > 0 else m.end() + 240]
        ks = [int(x) for x in re.findall(r'@图\s*(\d+)', tail)]
        if not ks:
            ri = -1
        else:
            uniq = sorted(set(ks))
            if len(uniq) == 1:
                ri = (uniq[0] - 1) if uniq[0] != 1 else -1
            else:
                cand = [k for k in ks if k != ks[0]] or ks[1:]
                ri = (max(cand) - 1) if cand else -1
        segs.append((t0, t1, ri))
    return sorted(segs) if segs else None


def maybe_product_cards(images, cfg=None):
    """段首「产品卡」：把参考图整支瓶按真实像素铺进画面（真字、真色、比模型画的更清晰）。

    为什么不靠掩膜贴片：模型画出来的瓶型和参考图对不上时（这次 EL 瓶被画成宽矮瓶），
    掩膜四角透视要么把标签拉变形、要么只能贴半透明鬼影；整支替换才是干净的。
    做法：每个脚本时间段开头的 `label_card_seconds` 秒，用参考图整瓶（按帧高
    `label_card_height` 缩放）叠在「本帧高斯模糊 + 压暗」的虚化背景上，带 0→6%
    缓推和 0.18s 交叉淡化，末尾自然切回原片。人物口播与原生配音全保留。
    """
    import cv2, torch

    cfg = cfg or {}
    if images is None or not int(cfg.get("label_card_enable", DEFAULTS["label_card_enable"])):
        return images
    if images.dim() != 4 or images.shape[0] < 8:
        return images
    ref_files = cfg.get("ref_files") or []
    files, refs = _load_refs_from_assets(cfg)
    if not any(r is not None for r in refs):
        _log_once("产品卡跳过：资产清单里的参考图读不到（input\\bsai_assets\\images\\ 下按原名取）")
        return images
    plan = _time_ref_plan(cfg.get("prompt_text"))
    if not plan:
        _log_once("产品卡跳过：脚本里没有解析到「N-M秒：…@图K」排期")
        return images

    n, H, W = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    fps = float(cfg.get("fps", 24) or 24)
    dur = float(cfg.get("label_card_seconds", DEFAULTS["label_card_seconds"]))
    fade = float(cfg.get("label_card_fade", DEFAULTS["label_card_fade"]))
    hgt = float(cfg.get("label_card_height", DEFAULTS["label_card_height"]))
    zoom = float(cfg.get("label_card_zoom", DEFAULTS["label_card_zoom"]))

    was_u8 = images.dtype == torch.uint8
    out = images.float().div_(255.0) if was_u8 else images.clone()
    made = 0
    for t0, _t1, ri in plan:
        if ri < 0 or ri >= len(refs) or refs[ri] is None:
            continue
        ref = refs[ri]
        i0 = int(round(t0 * fps))
        i1 = min(n, int(round((t0 + dur) * fps)))
        nf = max(1, i1 - i0)
        fade_n = max(1, int(round(fade * fps)))
        for k in range(nf):
            i = i0 + k
            if i >= n:
                break
            u = k / max(1, nf - 1)
            # 缓推：从「整瓶」推到「标签特写」。标签约占瓶高 label_frac，
            # 末态让标签占画面 label_fill，靠参考图自身分辨率撑住清晰度。
            ez = u * u * (3.0 - 2.0 * u)
            s_max = float(cfg.get("label_card_max_scale", DEFAULTS["label_card_max_scale"]))
            th = max(64, int(round(H * hgt * (1.0 + (s_max - 1.0) * ez))))
            tw = max(8, int(round(ref["rgba"].shape[1] * th / ref["rgba"].shape[0])))
            # 背景：本帧虚化 + 压暗，保留现场光与运动感
            base = out[i].numpy()
            bk = cv2.GaussianBlur(base, (0, 0), 16.0) * 0.55 + 0.06
            interp = cv2.INTER_AREA if th < ref["rgba"].shape[0] else cv2.INTER_CUBIC
            fg = cv2.resize(ref["rgba"], (tw, th), interpolation=interp)
            x0 = (W - tw) // 2
            # 末态把瓶身标签中心（约 0.565 瓶高）压到画面中心
            y0 = int(round((H - th) * 0.5 * (1.0 - ez) + (0.5 * H - 0.565 * th) * ez))
            sx0, sy0 = max(0, x0), max(0, y0)
            fx0, fy0 = max(0, -x0), max(0, -y0)
            cw = min(tw - fx0, W - sx0)
            ch = min(th - fy0, H - sy0)
            if cw <= 4 or ch <= 4:
                continue
            fg_c = fg[fy0:fy0 + ch, fx0:fx0 + cw]
            sub = bk[sy0:sy0 + ch, sx0:sx0 + cw]
            a = np.clip(fg_c[:, :, 3], 0.0, 1.0)[:, :, None]
            comp = sub * (1.0 - a) + fg_c[:, :, :3] * a
            comp = _grain(comp, sub, float(cfg.get("label_paste_grain", DEFAULTS["label_paste_grain"])))
            # 推到标签特写时补一点锐度，抵掉放大带来的软
            if ez > 0.55:
                comp = _sharpen(comp, 0.55 * (ez - 0.55) / 0.45)
            bk[sy0:sy0 + ch, sx0:sx0 + cw] = comp
            # 交叉淡化：进/出各 fade 秒
            w = 1.0
            if k < fade_n:
                w = (k + 1) / (fade_n + 1)
            elif k >= nf - fade_n:
                w = max(0.0, (nf - k) / (fade_n + 1))
            blended = base * (1.0 - w) + bk * w
            out[i] = torch.from_numpy(np.clip(blended, 0.0, 1.0).astype(np.float32))
            made += 1
    if made:
        _log(f"v2.315 段首产品卡：{made} 帧按参考图整瓶铺入（段 "
             f"{[(round(a,1), round(b,1), os.path.basename(refs[k]['path']) if (k >= 0 and k < len(refs) and refs[k]) else '-') for a,b,k in plan]}，"
             f"高 {hgt:.0%} 帧高，缓推 {zoom:.0%}，交叉淡化 {fade:.2f}s）")
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out


def _comfy_root():
    """ComfyUI 根：优先 folder_paths.base_path，其次插件目录上两级。"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        import folder_paths
        root = getattr(folder_paths, "base_path", root) or root
    except Exception:  # noqa: BLE001
        pass
    return root


def _deghost_median(frame, core, k_px):
    """去鬼影：把原片这块用中值滤波压掉模型自画的伪字（笔画 3~8px 会被吃掉），
    只在中值核尺度上动笔迹，玻璃高光/gradient 基本保留。"""
    import cv2
    if k_px < 3:
        return frame
    k = int(int(k_px) | 1)
    k = max(3, min(31, k))
    u8 = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
    med = cv2.medianBlur(u8, k).astype(np.float32) / 255.0
    return frame * (1.0 - core[:, :, None]) + med * core[:, :, None]


def maybe_paste_labels(images, cfg=None):
    """入口：把参考产品图上的**印刷字墨层**贴回产品面（v2.328）。

    为什么要"只贴墨层"而不是整块面板：整块贴会把参考图的底板材质（黑瓶/白罐）
    一起搬进模型画的玻璃瓶，真机 A/B 就是一块贴纸色块 + 低对比字。墨层只搬笔画
    像素，瓶身材质仍由模型画面承担，字变成参考图上的真字。

    流程：
      1. 参考图取标签面板（归一化比例落在瓶身中段），从面板抽"墨层" α
         （局部中值背景差 = 笔画），不搬底板颜色；
      2. 画面侧按 SAM3 逐帧瓶身掩膜取四角，同一组归一化比例算出面板四角，
         透视把墨层投上去（跟缩放/平移/倾斜走）；
      3. 投之前先用中值滤波把原片这块模型自画的伪字压掉（去鬼影），再叠真字——
         字是真字且逐帧稳定，从根上消掉"标签字逐帧重造"的闪烁。

    任何异常都原样返回输入，绝不因为贴片把整次渲染搞挂。
    """
    import cv2
    if images is None:
        return images
    if cfg is None:
        try:
            from bsai_h3_refvsr_fix import _run_cfg_from_extender, DEFAULTS as _RD
            cfg = _run_cfg_from_extender() or {}
            for k, v in _RD.items():
                cfg.setdefault(k, v)
        except Exception:  # noqa: BLE001
            cfg = dict(DEFAULTS)
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, v)
    if not int(cfg.get("label_paste_enable", 1)):
        return images

    was_u8 = images.dtype == torch.uint8
    src = images.float().div_(255.0) if was_u8 else images.detach().float().clamp(0.0, 1.0)
    if src.dim() != 4:
        return images

    try:
        from bsai_h3_refvsr_fix import _ROI_STATE
    except Exception:  # noqa: BLE001
        return images
    masks = _ROI_STATE.get("masks")
    n = int(src.shape[0])
    if masks is None or int(masks.shape[0]) < n:
        _log("跳过：没有逐帧主体掩膜（跟踪未产出）")
        return images

    _files, _refs_all = _load_refs_from_assets(cfg)
    refs, idx_map = [], []
    for _k, _r in enumerate(_refs_all):
        if _r is not None:
            refs.append(_r)
            idx_map.append(_k)
    if not refs:
        _log("跳过：资产清单里的参考图读不到（input\\bsai_assets\\images\\ 下按原名取）")
        return images

    H, W = int(src.shape[1]), int(src.shape[2])
    inset = float(cfg.get("label_paste_inset", DEFAULTS["label_paste_inset"]))
    grain = float(cfg.get("label_paste_grain", DEFAULTS["label_paste_grain"]))
    max_err = float(cfg.get("label_paste_max_aspect_err", DEFAULTS["label_paste_max_aspect_err"]))
    fps = float(cfg.get("fps", 24) or 24)
    panel_mode = bool(int(cfg.get("label_paste_panel_mode", DEFAULTS["label_paste_panel_mode"])))
    panel_uv = cfg.get("label_paste_panel", DEFAULTS["label_paste_panel"])
    ink_mode = bool(int(cfg.get("label_paste_ink_mode", DEFAULTS["label_paste_ink_mode"])))
    if panel_mode:
        strength = float(cfg.get("label_paste_panel_strength",
                                 DEFAULTS["label_paste_panel_strength"]))
    else:
        strength = float(cfg.get("label_paste_strength", DEFAULTS["label_paste_strength"]))
    deghost = bool(int(cfg.get("label_paste_deghost", DEFAULTS["label_paste_deghost"])))
    deghost_k = float(cfg.get("label_paste_deghost_k", DEFAULTS["label_paste_deghost_k"]))
    smooth = float(cfg.get("label_paste_smooth", DEFAULTS["label_paste_smooth"]))
    smooth = min(0.95, max(0.0, smooth))
    max_de = float(cfg.get("label_paste_max_de", DEFAULTS["label_paste_max_de"]))

    # 脚本排期里的 @图K 是**资产槽位**，这里换算成本函数的局部 refs 下标
    _plan_raw = _time_ref_plan(cfg.get("prompt_text"))
    plan = None
    if _plan_raw:
        plan = [(a, b, (idx_map.index(k) if k in idx_map else -1)) for a, b, k in _plan_raw]
    if plan:
        _log("脚本排期：" + "  ".join(
            f"{a:g}-{b:g}s→{os.path.basename(refs[k]['path']) if k >= 0 else '不贴'}"
            for a, b, k in plan))

    out = src.clone()
    quads = [None] * n
    pick = {}
    for i in range(n):
        m = masks[i].numpy().astype(np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        if m.sum() < 0.01 * H * W or m.sum() > 0.70 * H * W:
            continue
        ncc, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if ncc <= 1:
            continue
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == idx).astype(np.uint8)
        q, aspect = _frame_quad(m, W, H)
        if q is None:
            continue
        if plan:
            t = i / max(fps, 1e-6)
            hit = None
            for a0, a1, k in plan:
                if a0 - 0.05 <= t <= a1 + 0.05:
                    hit = k
                    break
            if hit is None:
                hit = min(plan, key=lambda s: min(abs(t - s[0]), abs(t - s[1])))[2]
            if hit < 0:
                continue          # 这一段没有产品参考图（纯人物/环境镜），不贴
            best = hit
            # 墨层模式不按主色闸（贴的是笔画不是底板）；只有旧的整瓶模式才用主色+长宽比闸
            if not ink_mode:
                fam = cv2.erode(m, np.ones((3, 3), np.uint8))
                if fam.sum() < 32:
                    fam = m
                f_lab = cv2.cvtColor(src[i].numpy().astype(np.float32),
                                    cv2.COLOR_RGB2LAB)[fam > 0].mean(axis=0)
                dE = [float(np.linalg.norm(f_lab - r["lab"])) for r in refs]
                ok = abs(np.log(max(aspect, 1e-3) / max(refs[best]["aspect"], 1e-3))) <= max_err \
                    and dE[best] <= max_de
                if not ok:
                    alt = [j for j in range(len(refs))
                           if j != best and dE[j] <= max_de
                           and abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))) <= max_err]
                    if not alt:
                        continue
                    best = min(alt, key=lambda j: dE[j])
                    _log_once(f"脚本@图 与画面主色不符，改贴主色更近的 {os.path.basename(refs[best]['path'])}"
                              f"（ΔE {dE[best]:.1f}）")
        else:
            cand = [j for j in range(len(refs))
                    if abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))) <= max_err]
            if not cand:
                cand = list(range(len(refs)))
            if ink_mode:
                best = min(cand, key=lambda j: abs(np.log(max(aspect, 1e-3)
                                                         / max(refs[j]["aspect"], 1e-3))))
            else:
                fam = cv2.erode(m, np.ones((3, 3), np.uint8))
                if fam.sum() < 32:
                    fam = m
                f_lab = cv2.cvtColor(src[i].numpy().astype(np.float32),
                                    cv2.COLOR_RGB2LAB)[fam > 0].mean(axis=0)
                dE = [float(np.linalg.norm(f_lab - r["lab"])) for r in refs]
                best = min(cand, key=lambda j: dE[j] + 20 * abs(
                    np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))))
        quads[i] = (q, best)
        pick[best] = pick.get(best, 0) + 1

    cover = len([1 for q in quads if q is not None]) / max(n, 1)
    if cover < float(cfg.get("label_paste_min_cover", DEFAULTS["label_paste_min_cover"])):
        _log(f"跳过：可贴帧只占 {cover:.0%}（< {float(cfg.get('label_paste_min_cover', 0.2)):.0%}），"
             f"宁可不贴也不交半条有字半条没字的片")
        return images

    # 时间轴平滑：四角 EMA（0.78 ≈ 每帧只走 22%），把逐帧抖动/呼吸压住
    prev = None
    used = 0
    for i in range(n):
        q = quads[i][0].copy() if quads[i] is not None else None
        if q is None:
            if prev is None:
                continue
            q, ri = prev[0].copy(), prev[1]
        else:
            ri = quads[i][1]
        if prev is not None:
            q = smooth * q + (1.0 - smooth) * prev[0]
        prev = (q, ri)
        ref = refs[ri]
        frame = out[i].numpy()
        wreg = None
        ph = 0.0
        if panel_mode:
            pn = _ref_panel(ref, panel_uv)
            if pn is None:
                continue
            tq = _panel_quad(q.astype(np.float32), panel_uv)
            M = cv2.getPerspectiveTransform(pn["quad"].astype(np.float32), tq.astype(np.float32))
            wrgb = cv2.warpPerspective(
                pn["rgb"], M, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            src_a = pn["ink"] if ink_mode else pn["alpha"]
            wa = cv2.warpPerspective(
                src_a, M, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            # 面板区域（整块）：去鬼影按整块压，伪字才不会只被压到新笔画底下那几笔
            wreg = cv2.warpPerspective(
                pn["region"], M, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            wreg = np.clip(wreg, 0.0, 1.0)
            ph = float(np.linalg.norm(tq[3] - tq[0]))
            if ink_mode:
                gain = float(cfg.get("label_paste_ink_gain", DEFAULTS["label_paste_ink_gain"]))
                core = np.clip(cv2.GaussianBlur(np.clip(wa, 0.0, 1.0), (0, 0), 0.8) * gain, 0.0, 1.0)
                core *= wreg
            else:
                core = cv2.GaussianBlur(np.clip(wa, 0.0, 1.0), (0, 0), 0.8) * wreg
        else:
            M = cv2.getPerspectiveTransform(ref["quad"].astype(np.float32), q.astype(np.float32))
            wrgba = cv2.warpPerspective(
                ref["rgba"], M, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            wrgb = wrgba[:, :, :3]
            walpha = np.clip(wrgba[:, :, 3], 0.0, 1.0)
            core = _kernel_from_alpha(walpha, inset)
        a = core[:, :, None] * strength
        if float(a.max()) < 0.02:
            continue
        if deghost:
            k_px = deghost_k * max(ph if ph > 0 else 420.0, 8.0)
            dreg = wreg if wreg is not None else core
            frame_eff = _deghost_median(frame, dreg, max(3, int(round(k_px))))
        else:
            frame_eff = frame
        sel = a[:, :, 0] > 0.35
        if sel.sum() >= 32:
            if not ink_mode:
                wrgb = _color_match(wrgb, frame, sel)
        wrgb = _grain(wrgb, frame, grain)
        blend = frame_eff * (1.0 - a) + wrgb * a
        out[i] = torch.from_numpy(np.clip(blend, 0.0, 1.0).astype(np.float32))
        used += 1

    if used:
        names = {ri: os.path.basename(refs[ri]["path"]) for ri in pick}
        if ink_mode:
            _log(f"v2.328 标签墨层贴片：{used}/{n} 帧贴回真字笔画（参考图 {names}，"
                 f"面板 {tuple(round(float(x), 2) for x in panel_uv)} 归一化，强度 {strength:.2f}，"
                 f"去鬼影中值核 {deghost_k:.3f}×面板高，四角 EMA {smooth:.2f}，颗粒 {grain:.2f}）")
        else:
            _log(f"v2.315 标签透视贴片：{used}/{n} 帧贴回真字（参考图 {names}，"
                 f"强度 {strength:.2f}，内缩 {inset:.0%}，颗粒 {grain:.2f}）")
    else:
        _log("跳过：没有任何帧通过几何闸")
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out
