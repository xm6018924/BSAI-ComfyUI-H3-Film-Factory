# -*- coding: utf-8 -*-
"""v2.328 参考产品整瓶插入（跟踪驱动，非"贴纸"）。

为什么不是"贴标签面板"：真机 A/B（2026-12-31 01:0x，2.8s 帧）证明，把参考图的
标签面板或墨层贴到模型画的瓶身上，只要模型画的瓶型/材质和参考图不一致（这次画成
透明玻璃瓶 vs 参考黑瓶），结果就是一块贴纸色块或一层发灰的鬼字。**整瓶插入**没有
这个问题：参考图原瓶（真字、真材质）按 SAM3 逐帧掩膜跟着手走，瓶身像素整体替换，
手指等前景仍按掩膜保留在前面，边缘羽化 + 场景亮度对齐 + 回灌颗粒。

v2.323 口径不变：只按资产库槽位取图（脚本写 @图K 就用第 K 张），不按名字匹配。
"""

import os
import numpy as np
import torch

_TAG = "[H3 ProductInsert]"


def _log(msg):
    print(f"{_TAG} {msg}", flush=True)


_SEEN = set()


def _log_once(msg):
    if msg in _SEEN:
        return
    _SEEN.add(msg)
    _log(msg)


def _light_match(src, dst, sel):
    """只做亮度中位对齐（保住参考瓶自己的色相/饱和度），限制在 0.80~1.25。"""
    import cv2
    if int(sel.sum()) < 64:
        return src
    a = cv2.cvtColor(np.clip(src, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)[:, :, 0]
    b = cv2.cvtColor(np.clip(dst, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)[:, :, 0]
    ma = float(np.median(a[sel])) + 1e-3
    mb = float(np.median(b[sel])) + 1e-3
    r = min(1.25, max(0.80, mb / ma))
    return np.clip(src * r, 0.0, 1.0)


def maybe_insert_product(images, cfg=None):
    """把资产库里的参考产品整瓶插进画面（跟踪驱动）。任何异常原样返回。"""
    import cv2
    if images is None:
        return images
    if cfg is None:
        try:
            from bsai_h3_refvsr_fix import _run_cfg_from_extender
            cfg = _run_cfg_from_extender() or {}
        except Exception:  # noqa: BLE001
            cfg = {}
    if not int(cfg.get("label_insert_enable", 0)):
        return images

    from bsai_h3_label_paste import (_load_refs_from_assets, _time_ref_plan,
                                     _frame_quad, _grain, DEFAULTS as _LD)
    try:
        from bsai_h3_refvsr_fix import _ROI_STATE
    except Exception:  # noqa: BLE001
        return images

    masks = _ROI_STATE.get("masks")
    n = int(images.shape[0])
    if masks is None or int(masks.shape[0]) < n:
        _log("跳过：没有逐帧主体掩膜（SAM3 跟踪未产出）")
        return images

    _files, _refs_all = _load_refs_from_assets(cfg)
    refs, idx_map = [], []
    for k, r in enumerate(_refs_all):
        if r is not None:
            refs.append(r)
            idx_map.append(k)
    if not refs:
        _log("跳过：资产库参考图读不到")
        return images

    H, W = int(images.shape[1]), int(images.shape[2])
    fps = float(cfg.get("fps", 24) or 24)
    strength = float(cfg.get("label_insert_strength", 1.0))
    feather = float(cfg.get("label_insert_feather", 0.010))
    shrink = float(cfg.get("label_insert_shrink", 0.004))
    smooth = float(cfg.get("label_insert_smooth", 0.80))
    grain = float(cfg.get("label_paste_grain", _LD["label_paste_grain"]))
    min_cover = float(cfg.get("label_insert_min_cover", 0.35))
    max_err = float(cfg.get("label_paste_max_aspect_err", _LD["label_paste_max_aspect_err"]))

    plan = None
    _raw = _time_ref_plan(cfg.get("prompt_text"))
    if _raw:
        plan = [(a, b, (idx_map.index(k) if k in idx_map else -1)) for a, b, k in _raw]
        _log_once("脚本排期：" + "  ".join(
            f"{a:g}-{b:g}s→{os.path.basename(refs[k]['path']) if k >= 0 else '不插'}"
            for a, b, k in plan))

    was_u8 = images.dtype == torch.uint8
    src = images.float().div_(255.0) if was_u8 else images.detach().float().clamp(0.0, 1.0)
    out = src.clone()

    quads = [None] * n
    pick = {}
    for i in range(n):
        m = masks[i].numpy().astype(np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        if m.sum() < 0.01 * H * W or m.sum() > 0.70 * H * W:
            continue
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
                continue
            best = hit
        else:
            cand = [j for j in range(len(refs))
                    if abs(np.log(max(aspect, 1e-3) / max(refs[j]["aspect"], 1e-3))) <= max_err]
            best = min(cand, key=lambda j: abs(np.log(max(aspect, 1e-3)
                                                     / max(refs[j]["aspect"], 1e-3)))) if cand else 0
        quads[i] = (q, best)
        pick[best] = pick.get(best, 0) + 1

    cover = len([1 for q in quads if q is not None]) / max(n, 1)
    if cover < min_cover:
        _log(f"跳过：可插帧只占 {cover:.0%}（< {min_cover:.0%}），不交半条有瓶半条没瓶的片")
        return images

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
        M = cv2.getPerspectiveTransform(ref["quad"].astype(np.float32), q.astype(np.float32))
        wrgba = cv2.warpPerspective(
            ref["rgba"], M, (W, H), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        wrgb = wrgba[:, :, :3]
        wa = np.clip(wrgba[:, :, 3], 0.0, 1.0)

        # 前景保护：只用 SAM3 产品掩膜（手指/脸不在掩膜里，天然压在产品前面）
        mk = masks[i].numpy().astype(np.float32)
        if mk.shape != (H, W):
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR)
        mk = (mk > 0.5).astype(np.float32)
        base = min(H, W)
        ks = max(3, int(round(shrink * base)) | 1)
        mk = cv2.erode(mk, np.ones((ks, ks), np.uint8))
        mk = cv2.GaussianBlur(mk, (0, 0), max(1.0, feather * base))
        a = (wa * mk)[:, :, None] * strength
        if float(a.max()) < 0.02:
            continue

        sel = a[:, :, 0] > 0.35
        wrgb = _light_match(wrgb, frame, sel)
        wrgb = _grain(wrgb, frame, grain)
        blend = frame * (1.0 - a) + wrgb * a
        out[i] = torch.from_numpy(np.clip(blend, 0.0, 1.0).astype(np.float32))
        used += 1

    if used:
        names = {ri: os.path.basename(refs[ri]["path"]) for ri in pick}
        _log(f"v2.328 参考产品整瓶插入：{used}/{n} 帧（参考图 {names}，"
             f"跟踪四角 EMA {smooth:.2f}，前景保护=产品掩膜腐蚀 {shrink:.3f}×短边 + 羽化 "
             f"{feather:.3f}×短边，亮度中位对齐，颗粒 {grain:.2f}）")
    else:
        _log("跳过：没有帧通过闸门")
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out
