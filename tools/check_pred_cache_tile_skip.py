# -*- coding: utf-8 -*-
"""v2.161 分块二采 PredCache 直通自检。

实机故障(2026-12-17): 二采被 #49 兜底翻成 6 块空间分块后, CACHE 命中步崩在
bsai_h3_pred_cache.py `h + residual`: h=57340(tile 几何) 与 residual=69172(整帧
缓存残差) dim0 不匹配, 二采回退主采样结果。根因: 残差预测块缓存的残差按整帧
hidden 几何保存, 空间分块下每个 tile 几何不同, 跨 tile 复用非法。

本检查覆盖四条, 任何一条回归都会让分块二采再次崩形状或错误复用过期残差:
  1) builtins 进程级计数器置位(tile 段内)时钩子直通完整计算, 不存/不读残差、不推进状态;
  2) 残差几何与当前 hidden 漂移时丢弃过期残差、退回完整计算, 不做 h+residual;
  3) _full 写入残差前 snapshot 几何不符时丢弃快照, 不写跨几何残差;
  4) spatial_tiles 源码在 tile 循环内 push 计数器、finally 复位(与 TST 同一通道)。
"""
import builtins
import importlib.util
import os
import sys

import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(("[PASS] " if ok else "[FAIL] ") + name + (("  -> " + str(detail)) if detail else ""))


def load(mod_name, rel):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(BASE, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_args(tokens, ch=8, sigmas=(0.2047,)):
    return {
        "img": torch.randn(tokens, ch),
        "t_emb": torch.randn(1, ch),
        "mod_segments": None,
        "layout": None,
        "transformer_options": {
            "sigmas": list(sigmas),
            "sample_sigmas": [0.4381, 0.2047, 0.0],
            "uuids": ["probe-uuid"],
            "cond_or_uncond": [1],
        },
        "block_count": 8,
    }


def main():
    pc = load("v2161_pred_cache", "bsai_h3_pred_cache.py")
    tiles = load("v2161_tiles", "bsai_h3_spatial_tiles.py")

    cache = pc.BSAIH3PredCache(threshold=0.12, device="cpu", depth=0.5, mcs=2, verbose=False)
    check("PredCache 默认启用", cache.enabled is True, cache.enabled)

    # 1) tile 段内(计数器>0)直通: original 只跑一次, 不建残差、不留 current。
    calls = {"n": 0}

    def orig_pass(args):
        calls["n"] += 1
        return {"img": args["img"]}

    args = _make_args(100)
    setattr(builtins, pc._PRED_CACHE_TILE_KEY, 1)
    try:
        out = cache(args, {"original_block": orig_pass})
    finally:
        setattr(builtins, pc._PRED_CACHE_TILE_KEY, 0)
    check("tile 段内直通完整计算(original 调 1 次)", calls["n"] == 1, calls["n"])
    check("tile 段内不留 current(不抓 snapshot)", cache.current is None)
    stream = next(iter(cache.streams.values())) if cache.streams else None
    check("tile 段内不写残差", stream is None or stream.residual is None)

    # 2) 几何漂移保护: 手工塞入整帧几何残差, 当前 hidden 是 tile 几何 -> 丢弃残差走完整。
    cache2 = pc.BSAIH3PredCache(threshold=0.12, device="cpu", depth=0.5, mcs=2, verbose=False)
    to = args["transformer_options"]
    st = cache2.streams.setdefault(pc._stream_key(to), pc._Stream())
    st.last_sigma = 0.2047
    st.steps = 1
    st.consecutive = 0
    st.residual = torch.randn(120, 8)  # 整帧 120 token, 当前 tile 100 token
    args2 = _make_args(100)

    calls2 = {"n": 0}

    def orig_full(a):
        calls2["n"] += 1
        return {"img": a["img"]}

    out2 = cache2(args2, {"original_block": orig_full})
    # 先跑前 k 块探测, 发现几何漂移再退回完整步 -> original 共 2 次, 输出当前 tile 几何。
    check("残差几何漂移时退回完整计算(不做 h+residual)",
          calls2["n"] == 2 and out2["img"].shape[0] == 100,
          f"calls={calls2['n']} shape={tuple(out2['img'].shape)}")
    check("漂移后过期残差被清空", st.residual is None)

    # 3) _full 写残差前 snapshot 几何不符 -> 丢弃快照, 不写跨几何残差。
    cache3 = pc.BSAIH3PredCache(threshold=0.12, device="cpu", depth=0.5, mcs=2, verbose=False)
    st3 = cache3.streams.setdefault(pc._stream_key(to), pc._Stream())
    cache3.take_snapshot(torch.randn(120, 8))  # 旧整帧快照
    args3 = _make_args(100)

    def orig_h(a):
        return {"img": a["img"]}

    cache3._full(st3, args3, orig_h, 8)
    check("snapshot 几何不符时不写残差", st3.residual is None)

    # 4) spatial_tiles 源码: tile 循环内 push 计数器, finally 复位。
    src = open(os.path.join(BASE, "bsai_h3_spatial_tiles.py"), "r", encoding="utf-8").read()
    check("spatial_tiles 定义 PredCache 计数器 key", "_PRED_CACHE_TILE_KEY" in src)
    check("tile 段进入时计数器 +1", "_pred_cache_prev + 1" in src)
    check("finally 内复位 PredCache 计数器",
          "_PRED_CACHE_TILE_KEY, _pred_cache_prev" in src)

    print()
    if FAIL:
        print("FAILED %d / %d" % (len(FAIL), len(FAIL) + len(PASS)))
        for f in FAIL:
            print("  - " + f)
        return 1
    print("全部通过 (%d 条 v2.161 分块二采 PredCache 直通自检)" % len(PASS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
