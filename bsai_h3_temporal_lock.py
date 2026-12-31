# -*- coding: utf-8 -*-
"""v2.328 产品区时间轴锁定（在管线内，非事后修）。

问题（真机 2026-12-31 00:5x，`h3_clip_2456_1_1798645501.mp4` 逐帧量测）：
产品区残差 9.08、背景 1.49；2.6→3.0s 连续 8 帧里标签字一路换字、反光位移。
根因是标签上的印刷字在 960×544 一采里只有约 120px，模型画不出真笔画，二采
σ0.62 与产品区窗口 σ0.5/0.6 又各自独立低噪重采样 → 笔画每帧重抽一次。

两条"贴像素"的路真机 A/B 都不可用（见 ab_panel.jpg / ab_insert.jpg）：
  · 面板贴片 → 一块深色贴纸 + 双层字；
  · 整瓶插入 → 参考瓶被四角拉扁 + 下部白带 + 硬边。
所以不再改产品像素来源，只做**时间轴锁定**：把模型每帧重抽出来的高频抖动在
时间上按中值+IIR 压住。产品的位置/光影/运动全保留，只有"逐帧换字"被抹平。
"""
import os
import numpy as np
import torch

_TAG = "[H3 TemporalLock]"


def _log(msg):
    print(f"{_TAG} {msg}", flush=True)


def maybe_lock_product(images, cfg=None, masks=None):
    """产品区时间轴锁定。images [T,H,W,3] float 或 uint8；masks [T,H,W] 0/1（可省）。

    v2.328b（2026-12-31 01:11 真机）：不能在这层 `from bsai_h3_refvsr_fix import
    _ROI_STATE` —— 插件以包相对方式导入时（`custom_nodes.BSAI-...-Factory.bsai_h3_refvsr_fix`）
    那是**另一个模块实例**，`_ROI_STATE` 是空的，于是日志出现
    「跳过：没有逐帧主体掩膜（SAM3 跟踪未产出）」，而同一轮 ROI 精修明明 243/243 帧
    都有掩膜。改由调用方（`maybe_polish_frames`）直接把 state 里的 masks 传进来。
    """
    import cv2
    if images is None:
        return images
    if cfg is None:
        try:
            from bsai_h3_refvsr_fix import _run_cfg_from_extender
            cfg = _run_cfg_from_extender() or {}
        except Exception:  # noqa: BLE001
            cfg = {}
    if not int(cfg.get("temporal_lock_enable", 0)):
        return images
    if masks is None:
        try:
            from bsai_h3_refvsr_fix import _ROI_STATE
            masks = _ROI_STATE.get("masks")
        except Exception:  # noqa: BLE001
            masks = None
    n = int(images.shape[0])
    if masks is None or int(masks.shape[0]) < n:
        _log("跳过：没有逐帧主体掩膜（SAM3 跟踪未产出）")
        return images

    was_u8 = images.dtype == torch.uint8
    src = images.float().div_(255.0) if was_u8 else images.detach().float().clamp(0.0, 1.0)
    if src.dim() != 4:
        return images

    H, W = int(src.shape[1]), int(src.shape[2])
    win = int(cfg.get("temporal_lock_window", 3))
    win = max(3, min(5, win | 1))
    half = win // 2
    strength = float(cfg.get("temporal_lock_strength", 0.9))
    feather = float(cfg.get("temporal_lock_feather", 0.012))
    shrink = float(cfg.get("temporal_lock_shrink", 0.003))
    base = min(H, W)

    # 掩膜先按帧羽化（只在产品区内锁，手指/背景一寸不动）
    feats = []
    for i in range(n):
        m = masks[i].numpy().astype(np.float32)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        m = (m > 0.5).astype(np.float32)
        ks = max(3, int(round(shrink * base)) | 1)
        m = cv2.erode(m, np.ones((ks, ks), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, feather * base))
        feats.append(m[:, :, None])

    out = src.clone()
    flat = src.numpy()
    stack = np.empty((win,) + flat.shape[1:3] + (3,), np.float32)
    frames = [np.clip(f, 0.0, 1.0) for f in flat]
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        idx = list(range(lo, hi))
        if len(idx) < 3:
            continue
        while len(idx) < win:
            idx.append(idx[-1])
        for k, j in enumerate(idx[-win:] if len(idx) > win else idx):
            stack[k] = frames[j]
        med = np.median(stack[:len(idx) if False else win], axis=0)
        a = feats[i] * strength
        out[i] = torch.from_numpy(np.clip(frames[i] * (1.0 - a) + med * a, 0.0, 1.0).astype(np.float32))
    _log(f"v2.328 产品区时间轴锁定：{n} 帧，中值窗 {win}，强度 {strength:.2f}，"
         f"掩膜腐蚀 {shrink:.3f}×短边 + 羽化 {feather:.3f}×短边")
    if was_u8:
        out = out.mul(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return out
