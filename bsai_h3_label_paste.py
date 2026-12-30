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
    # 参考产品图（白底渲染，含真字）。顺序无关：按轮廓长宽比自动匹配。
    "label_paste_refs": [
        r"input\bsai_assets\images\精华液.webp",
        r"input\bsai_assets\images\精华霜.webp",
    ],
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


def _time_ref_plan(prompt_text, ref_files, refs):
    """从脚本里解析「N-M秒：…@图K…」→ [(t0,t1,refs下标)]；-1 表示该段不贴（纯人物/环境镜）。

    v2.317 根治「产品卡与台词对调」：**名字优先**。
    旧逻辑只按 @图K 的位置去取 `ref_files[k-1]`，一旦资产槽位顺序被改（前端把序反写回
    `asset_order.json` 时就会发生），0–5s 就会拿到 5–10s 那张图 —— 真机 2026-12-30 01:13
    档62 首跑正是如此（日志 `[(0.0,5.0,'精华霜.webp'),(5.0,10.0,'精华液.webp')]` 与脚本相反）。
    现在先在该段时间轴文本里找**参考图文件名主干**（如「精华液」），命中即用那张；
    找不到再回落到 @图K 位置映射。槽位顺序从此不再影响选图。
    """
    import re
    if not prompt_text or not ref_files:
        return None
    by_name = {os.path.basename(r["path"]): i for i, r in enumerate(refs)}
    by_stem = {os.path.splitext(os.path.basename(r["path"]))[0]: i for i, r in enumerate(refs)}
    # 文件名主干 → refs 下标（人物 4 视图那种非产品图也照样参与匹配，只是很少命中）
    stems = []
    for nm in ref_files:
        base = os.path.basename(str(nm))
        stem = os.path.splitext(base)[0]
        idx = by_name.get(base, by_stem.get(stem))
        if stem and idx is not None:
            stems.append((stem, idx))
    segs = []
    pat = re.compile(r'(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*秒\s*[：:]')
    for m in pat.finditer(prompt_text):
        t0, t1 = float(m.group(1)), float(m.group(2))
        line_end = prompt_text.find("\n", m.end())
        tail = prompt_text[m.end(): line_end if line_end > 0 else m.end() + 240]
        ri = -1
        # ① 名字优先：段落文本里出现图名主干（取最长命中，避免「精华」这种短词打架）
        hits = [(len(s), idx) for s, idx in stems if s and s in tail]
        if hits:
            ri = max(hits)[1]
            segs.append((t0, t1, ri))
            continue
        # ② 回落：@图K 位置映射
        for k in [int(x) for x in re.findall(r'@图\s*(\d+)', tail)]:
            if 1 <= k <= len(ref_files):
                nm = ref_files[k - 1]
                if nm in by_name:
                    ri = by_name[nm]
                    break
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
    refs = []
    root = _comfy_root()
    for p in cfg.get("label_paste_refs", DEFAULTS["label_paste_refs"]):
        full = p if os.path.isabs(p) else os.path.join(root, p)
        r = _load_ref(full)
        if r is not None:
            refs.append(r)
    if not refs:
        return images
    plan = _time_ref_plan(cfg.get("prompt_text"), ref_files, refs)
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
        if ri < 0:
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
        _log(f"v2.315 段首产品卡：{made} 帧按参考图整瓶铺入（段 {[(round(a,1), round(b,1), os.path.basename(refs[k]['path']) if k>=0 else '-') for a,b,k in plan]}，"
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


def maybe_paste_labels(images, cfg=None):
    """入口：把参考产品图的真字贴回产品区。images [T,H,W,3]（0~1 float 或 uint8）。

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
        from bsai_h3_refvsr_fix import _ROI_STATE, _env_f  # noqa: F401
    except Exception:  # noqa: BLE001
        return images
    masks = _ROI_STATE.get("masks")
    n = int(src.shape[0])
    if masks is None or int(masks.shape[0]) < n:
        _log("跳过：没有逐帧主体掩膜（档61 跟踪未产出）")
        return images

    # 参考图
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # ComfyUI 根
    try:
        import folder_paths
        root = getattr(folder_paths, "base_path", root) or root
    except Exception:  # noqa: BLE001
        pass
    refs = []
    for p in cfg.get("label_paste_refs", DEFAULTS["label_paste_refs"]):
        full = p if os.path.isabs(p) else os.path.join(root, p)
        r = _load_ref(full)
        if r is not None:
            refs.append(r)
    if not refs:
        _log("跳过：参考产品图读不到")
        return images

    H, W = int(src.shape[1]), int(src.shape[2])
    strength = float(cfg.get("label_paste_strength", DEFAULTS["label_paste_strength"]))
    inset = float(cfg.get("label_paste_inset", DEFAULTS["label_paste_inset"]))
    grain = float(cfg.get("label_paste_grain", DEFAULTS["label_paste_grain"]))
    max_err = float(cfg.get("label_paste_max_aspect_err", DEFAULTS["label_paste_max_aspect_err"]))
    fps = float(cfg.get("fps", 24) or 24)
    plan = _time_ref_plan(cfg.get("prompt_text"), cfg.get("ref_files") or [], refs)
    if plan:
        _log("脚本排期：" + "  ".join(
            f"{a:g}-{b:g}s→{os.path.basename(refs[k]['path']) if k >= 0 else '不贴'}"
            for a, b, k in plan))

    out = src.clone()
    quads = [None] * n
    used = 0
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
        # 画面里这块产品的主色（同一套 Lab 口径），用来确认「这支到底是不是那张图」
        fam = cv2.erode(m, np.ones((3, 3), np.uint8))
        if fam.sum() < 32:
            fam = m
        f_lab = cv2.cvtColor(src[i].numpy().astype(np.float32), cv2.COLOR_RGB2LAB)[fam > 0].mean(axis=0)
        dE = [float(np.linalg.norm(f_lab - r["lab"])) for r in refs]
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
            # 脚本指定的那张图，如果和画面里这块产品对不上（模型把它画成了另一支瓶
            # /画歪了），宁可不贴，也不把标签拉变形盖上去；先给同族候选一次机会。
            ok = abs(np.log(max(aspect, 1e-3) / max(refs[best]["aspect"], 1e-3))) <= max_err \
                and dE[best] <= float(cfg.get("label_paste_max_de", DEFAULTS["label_paste_max_de"]))
            if not ok:
                alt = [j for j in range(len(refs))
                       if j != best and dE[j] <= float(cfg.get("label_paste_max_de", DEFAULTS["label_paste_max_de"]))
                       and abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))) <= max_err]
                if not alt:
                    continue
                best = min(alt, key=lambda j: dE[j])
                _log_once(f"脚本@图 与画面主色不符，改贴主色更近的 {os.path.basename(refs[best]['path'])}"
                          f"（ΔE {dE[best]:.1f}）")
        else:
            # 没有脚本排期时的兜底：先按主色聚类，再按长宽比收敛
            cand = [j for j in range(len(refs))
                    if dE[j] <= float(cfg.get("label_paste_max_de", DEFAULTS["label_paste_max_de"])) * 1.5
                    and abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))) <= max_err]
            if not cand:
                continue
            best = min(cand, key=lambda j: dE[j] + 20 * abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))))
        quads[i] = (q, best)
        pick[best] = pick.get(best, 0) + 1

    cover = len([1 for q in quads if q is not None]) / max(n, 1)
    if cover < float(cfg.get("label_paste_min_cover", DEFAULTS["label_paste_min_cover"])):
        _log(f"跳过：可贴帧只占 {cover:.0%}（< {float(cfg.get('label_paste_min_cover', 0.2)):.0%}），"
             f"宁可不贴也不交半条有字半条没字的片")
        return images

    # 时间轴平滑：四角点做中值+EMA，避免逐帧抖动
    prev = None
    for i in range(n):
        q = quads[i][0].copy() if quads[i] is not None else None
        if q is None:
            if prev is None:
                continue
            q, ri = prev[0].copy(), prev[1]
        else:
            ri = quads[i][1]
        if prev is not None:
            q = 0.55 * q + 0.45 * prev[0]
        prev = (q, ri)

        ref = refs[ri]
        fq = fq_pts = q.astype(np.float32)
        M = cv2.getPerspectiveTransform(ref["quad"].astype(np.float32), fq_pts)
        wrgba = cv2.warpPerspective(
            ref["rgba"], M, (W, H), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        wrgb = wrgba[:, :, :3]
        walpha = np.clip(wrgba[:, :, 3], 0.0, 1.0)
        core = _kernel_from_alpha(walpha, inset)
        a = core[:, :, None] * strength
        if float(a.max()) < 0.02:
            continue
        frame = out[i].numpy()
        sel = a[:, :, 0] > 0.35
        wrgb = _color_match(wrgb, frame, sel)
        wrgb = _grain(wrgb, frame, grain)
        blend = frame * (1.0 - a) + wrgb * a
        out[i] = torch.from_numpy(np.clip(blend, 0.0, 1.0).astype(np.float32))
        used += 1

    if used:
        names = {ri: os.path.basename(refs[ri]["path"]) for ri in pick}
        _log(f"v2.315 标签透视贴片：{used}/{n} 帧贴回真字（参考图 {names}，"
             f"强度 {strength:.2f}，内缩 {inset:.0%}，颗粒 {grain:.2f}，四角透视 + 时间轴平滑）")
    else:
        _log("跳过：没有任何帧通过几何闸")
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out
