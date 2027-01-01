# -*- coding: utf-8 -*-
"""v2.342 显存硬回收 / 拒绝静默爬行 —— 自检脚本。

背景(job 2538, 2027-01-01):
  二采 delegate 卸载只放出 0.6GB(allocated 13.86GB), VAE decode 推到 16.4GB,
  下一段一采 free 只剩 4.31GB → DiT 19.5GB 装不进 → DynamicVRAM 逐层
  read_file_to_device, 首个前向 31 分钟无输出。

本脚本做两类检查:
  A. 静态: 三个新helper存在、BUILD已升级、两个调用点已接、兜底路径已接、
           拒绝爬行的门控存在、且预设①②③口径 token 未被改动。
  B. 行为: 用真实 nn.Module + CUDA 张量验证「摘 _parameters/_buffers 里的
           CUDA 条目」确实当场归还显存(不经过任何 .to() 转换),
           并验证 dynamic patcher 会被拒绝(避免误伤仍要用的 DiT)。

运行: python tools/check_vram_hard_free.py
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
SRC_PATH = os.path.join(PLUGIN, "extender.py")

FAILS = []


def ok(cond, msg):
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


with open(SRC_PATH, "r", encoding="utf-8") as f:
    SRC = f.read()

tree = ast.parse(SRC)
funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
lines = SRC.splitlines()

print("=== A. 静态检查 ===")
for name in ("_ff_release_patcher_gpu_weights", "_ff_vram_holder_probe", "_ff_vram_hard_free"):
    ok(name in funcs, f"helper 存在: {name}")

ok("+v2342-vram-hardfree-no-stream-crawl" in SRC, "BUILD 已追加 v2342 标记")

# 二采后卸载 + 段首兜底两个调用点
call_sites = [i + 1 for i, ln in enumerate(lines) if "_ff_vram_hard_free(" in ln]
ok(len(call_sites) >= 3, f"_ff_vram_hard_free 调用点数量={len(call_sites)} (二采后/段首/流式前抢救)")

# 兜底卸载路径也接上确定性释放
udef = funcs.get("_ff_unload_refine_delegate")
ud_src = ast.get_source_segment(SRC, udef) if udef else ""
ok("_ff_release_patcher_gpu_weights" in (ud_src or ""), "OOM/异常兜底卸载路径已接确定性释放")

# 拒绝静默爬行
w_src = ""
try:
    wdef = None
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "_h3_warn_stream_fallback":
            wdef = n
            break
    w_src = ast.get_source_segment(SRC, wdef) or ""
except Exception:
    w_src = ""
ok("BSAI_H3_STREAM_ABORT" in w_src, "流式退化门控存在(BSAI_H3_STREAM_ABORT)")
ok("RuntimeError" in w_src, "门控命中时明确抛错而非静默继续")
ok("chain cache" in w_src, "报错文案提示已完成 clip 可续接")

# 预设①②③ 口径 token 原样(本轮不得改动任何预设参数)
preset_tokens = [
    'BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)',
    'v2.213 预设① 口径',
]
missing = [t for t in preset_tokens if t not in SRC]
ok(not missing, f"预设①档口径代码仍原样 (缺失: {missing})")
bad = re.findall(r"steps\s*=\s*(?:7|8|9|10)\s*#\s*预设①", SRC)
ok(not bad, "没有偷偷改预设①步数")

print("=== B. 行为检查 ===")
try:
    import torch
    import torch.nn as nn
except Exception as e:  # pragma: no cover
    print(f"  [SKIP] torch 不可用: {e}")
    torch = None


def _load_helper(name, extra_ns=None):
    """只取单个函数源码执行, 避免 import 整个 extender(需要 ComfyUI 环境)。"""
    seg = ast.get_source_segment(SRC, funcs[name])
    ns = {"print": print}
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(seg, f"<{name}>", "exec"), ns)
    return ns[name]


if torch is not None:
    ns = {"_ff_oom_probe_log": lambda *_a, **_k: None}
    release = _load_helper("_ff_release_patcher_gpu_weights", ns)

    class _FakePatcher:
        def __init__(self, model, dynamic=False):
            self.model = model
            self.is_dynamic = lambda: dynamic
            self.patchish = {}

    # 1) 拒绝 dynamic patcher(不能摘仍要用的 DiT 权重)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nn.Linear(8, 8).to(dev)
    freed = release(_FakePatcher(m, dynamic=True), tag="test-dynamic")
    ok(freed == 0.0 and hasattr(m, "weight"), "dynamic patcher 被拒绝, 未动其权重")

    # 2) 非 dynamic: CUDA 张量条目被摘除且显存当场归还
    if dev == "cuda":
        try:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
        except Exception:
            base = 0
        big = nn.Module()
        big.proj = nn.Linear(4096, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        big.extra = nn.Parameter(torch.zeros(2048, 2048, device="cuda", dtype=torch.bfloat16))
        big.register_buffer("scale", torch.ones(1024, 1024, device="cuda", dtype=torch.float32))
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        freed = release(_FakePatcher(big), tag="test-dead")
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        ok(freed > 0.02, f"CUDA 张量释放生效: 归还 {freed:.3f}GB")
        ok(alloc_after < alloc_before, f"memory_allocated 下降 {alloc_before/1024**3:.2f}->{alloc_after/1024**3:.2f}GB")
        left_params = dict(big.proj._parameters)
        still_has = any(getattr(t, "is_cuda", False) for t in left_params.values())
        buf_left = [k for k, v in big._buffers.items() if getattr(v, "is_cuda", False)]
        ok(not still_has, "Linear 的 CUDA 权重条目已被摘除")
        ok(len(buf_left) == 0, "CUDA buffer 条目已被摘除")
        del big
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    else:
        print("  [SKIP] CUDA 不可用, 跳过显存归还实测")

print()
if FAILS:
    print(f"=== FAIL: {len(FAILS)} 项未通过 ===")
    for f in FAILS:
        print("  - " + f)
    sys.exit(1)
print("=== SYNC OK ===")
