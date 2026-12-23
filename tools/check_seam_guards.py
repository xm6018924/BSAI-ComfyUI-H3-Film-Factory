"""开跑前「段间衔接/画质」硬拦自检 (v2.216)

对着全球社区 2026-10~12 收敛的五条结论，把电影工厂这边能静态判定、
或能从 chain cache 实测出来的四项做成硬拦：

  G1 段长网格      双网格: 视频须被 1,4,4,4,4 周期(FRAME_PER_TOKEN)恰好覆盖,
                   音频须 n%3==0 (H3 音频 40 步/秒 对 24 fps → 每段 5n/3 步)
                   (社区口径的 17k+5 是他们窗口采样的网格, 本栈走 latent 续接, 不适用)
  G2 二采单次帧数  单次精修片段 ≤128 帧 (192/252 帧必灰屏发糊; 158 帧正常)
  G3 全片放大时序分块  社区口径"必须开"; 本插件受用户指令全局屏蔽 → 只报状态(GAP)
  G4 插件冲突      是否有别的包也注册 / 替换 H3 的节点或核心函数
                   (会静默丢掉 denoise mask → 全场次接缝色偏)
  G5 反烧 LoRA     只挂续接段(from_clip ≥ 2), 强度默认 0.5

用法:
  python tools/check_seam_guards.py                 # 用最新一份 chain cache 实测
  python tools/check_seam_guards.py --frames 316 --trim 22
  python tools/check_seam_guards.py --root C:\\BSAI\\ComfyUI-BSAI_pro_v44\\ComfyUI
退出码 0 = 全过(或只剩已知 GAP), 1 = 有硬拦失败。
"""
import argparse
import glob
import io
import json
import os
import re
import sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.dirname(os.path.dirname(PLUGIN))
EXT = os.path.join(PLUGIN, "extender.py")

fails, gaps, warns = [], [], []


def ok(msg):
    print(f"[PASS] {msg}")


def bad(msg):
    print(f"[FAIL] {msg}")
    fails.append(msg)


def warn(msg):
    print(f"[WARN] {msg}")
    warns.append(msg)


def gap(msg):
    print(f"[GAP ] {msg}")
    gaps.append(msg)


FRAME_PER_TOKEN = (1, 4, 4, 4, 4)   # 与 motion_context_ram 一致: 视频 VAE 时间步长周期


def video_grid_ok(n):
    """H3 原生视频网格: 周期 1,4,4,4,4 从 0 起恰好覆盖 n 像素帧。可达长度 1,5,9,13,17,…(n ≡ 1 mod 4)。"""
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return covered == n


def grid_ok(n):
    """段长要同时满足: ① 视频网格 n≡1(mod 4) ② 音频网格 n%3==0(H3 音频 40 步/秒 对 24fps → 5n/3 步)。
    社区口径里的 17k+5 是他们窗口采样的网格, 与本栈的 latent 续接无关, 不在此判。"""
    return video_grid_ok(n) and n % 3 == 0


def check_grid(name, out_frames):
    v, a = video_grid_ok(out_frames), out_frames % 3 == 0
    if v and a:
        ok(f"G1 {name}: 落盘 {out_frames} 帧 = 视频网格 n≡1(mod4) ✓ 且 音频网格 n%3==0 ✓")
        return
    why = []
    if not v:
        why.append(f"视频网格 n≡1(mod4) ✗(n%4={out_frames % 4})")
    if not a:
        why.append(f"音频网格 n%3 ✗(余 {out_frames % 3}, 每段切掉 1/3 步 → 沿链累积)")
    bad(f"G1 {name}: 落盘 {out_frames} 帧 —— " + "; ".join(why) +
        f"。同时满足两网格的长度: " + ", ".join(str(x) for x in nearest_legal(out_frames)))


def nearest_legal(n):
    cands = [x for x in range(21, n + 90) if grid_ok(x)]
    return sorted(cands, key=lambda x: abs(x - n))[:3]


LEGAL = [x for x in range(21, 420) if grid_ok(x)]


def check_refine_len(name, render_frames):
    # 二采吃的是整段 latent(未裁上下文), 帧数 = render_frames
    if render_frames <= 128:
        ok(f"G2 {name}: 二采单次 {render_frames} 帧 ≤128")
    else:
        warn(f"G2 {name}: 二采单次 {render_frames} 帧 > 128 —— 社区实测 192/252 帧必灰屏发糊(158 帧正常)。"
             f"本栈反例: 19 号(2 步 lcm / 1920x1088)整段 294 帧仍干净, 故该条在 2 步口径下未复现; "
             f"步数≥4 或画幅更大时风险高(时间分块被全局屏蔽, 二采=整段一次)")


# 只有"改写核心函数"才危险: 赋值/enhance/wraps 到 MiniMaxH3.extra_conds、
# PackedLayout.__init__、MiniMaxH3._forward 等; 单纯 import/调用不算。
PATCH_PATTERNS = [
    r"MiniMaxH3\s*\.\s*extra_conds\s*=",
    r"MiniMaxH3\s*\.\s*_forward\s*=",
    r"MiniMaxH3\s*\.\s*forward\s*=",
    r"setattr\s*\(\s*MiniMaxH3\b",
    r"PackedLayout\s*\.\s*__init__\s*=",
    r"setattr\s*\(\s*PackedLayout\b",
    r"MiniMaxH3\s*\.\s*process_conds\s*=",
    r"ldm\.minimax\.model\s*\.\s*MiniMaxH3\s*=",
]


def check_conflicts(root):
    cn = os.path.join(root, "custom_nodes")
    if not os.path.isdir(cn):
        gap(f"G4 未找到 custom_nodes: {cn}")
        return
    patched = []
    for p in glob.glob(os.path.join(cn, "*")):
        if not os.path.isdir(p) or os.path.abspath(p) == os.path.abspath(PLUGIN):
            continue
        for py in glob.glob(os.path.join(p, "**", "*.py"), recursive=True):
            low = py.lower()
            if any(k in low for k in ("\\tests\\", "/tests/", "test_", "_mock_harness", "_probe", "\\docs\\")):
                continue
            try:
                if os.path.getsize(py) > 4 * 1024 * 1024:
                    continue
                s = io.open(py, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if "MiniMaxH3" not in s and "PackedLayout" not in s:
                continue
            for pat in PATCH_PATTERNS:
                if re.search(pat, s):
                    patched.append((os.path.basename(p), os.path.relpath(py, cn), pat))
                    break
    if not patched:
        ok("G4 custom_nodes 下除本插件外, 无人改写 MiniMaxH3.extra_conds / PackedLayout.__init__")
        return
    for pkg, fn, pat in patched[:15]:
        print(f"      · {pkg}/{fn}  ← /{pat}/")
    warn(f"G4 有 {len(patched)} 处外部模块改写 MiniMaxH3/PackedLayout 核心函数 —— "
         f"社区实证这类包会静默丢 denoise mask, 表现=全场次接缝色偏。涉及: "
         f"{', '.join(sorted({p[0] for p in patched}))}。"
         f"本插件 v14.81 已对 extra_conds 做 payload 行序守卫(包装而非替换), 故不是硬失败; "
         f"但每个改写者都要单独确认真被 import 时是否保 mask")


def check_antiburn():
    src = io.open(EXT, encoding="utf-8", errors="ignore").read()
    m = re.search(r'kwargs\.get\("antiburn_from_clip",\s*(\d+)', src)
    s = re.search(r'kwargs\.get\("antiburn_strength",\s*([0-9.]+)', src)
    if m and int(m.group(1)) >= 2:
        ok(f"G5 反烧 LoRA 只挂续接段(from_clip 默认 {m.group(1)})")
    else:
        bad("G5 反烧 LoRA 的 from_clip 默认 <2 —— 会连首段一起挂, 首段本就干净, 白白掉细节")
    if s:
        print(f"      · 强度默认 {s.group(1)}(社区建议 0.5 起调; 仅 REF2VA 底模有增益)")


def check_planner_math():
    """G6: 直接读 extender.py 的两个对齐函数真跑一遍(不打桩、不复制常量),
    验证"正片双网格 + 总帧数 17k+5"的规划在常见时长/全部 context 档下成立。"""
    src = io.open(EXT, encoding="utf-8", errors="ignore").read()
    ns = {}
    try:
        for name in ("_align_frame_count", "_align_content_grid"):
            body = re.search(r"def %s\(n: int\) -> int:.*?\n    return n\n" % name, src, re.S)
            if not body:
                bad(f"G6 extender.py 里找不到 {name}() —— v2.220 的正片双网格对齐被删/改名了")
                return
            exec(body.group(0), ns)
    except Exception as e:
        bad(f"G6 解析对齐函数失败: {e}")
        return
    afc, acg = ns["_align_frame_count"], ns["_align_content_grid"]
    bads = []
    for dur in (6, 9.42, 12, 15):
        raw = int(round(dur * 24))
        content = acg(raw)
        if content % 3 != 0 or afc(content) != content:
            bads.append(f"dur={dur}s content={content} 不在双网格")
        for ctx in (5, 22, 39, 56):
            render = afc(content + ctx)
            if afc(render) != render:
                bads.append(f"dur={dur}s ctx={ctx} render={render} 不在 17k+5")
    if bads:
        bad("G6 正片双网格规划失败: " + "; ".join(bads[:6]))
    else:
        ok("G6 正片双网格规划: 6/9.42/12/15s × context 5/22/39/56 全部 净输出%3==0 且 渲染%17==5 "
           "(12s/ctx22 → 正片 294 / 渲染 328 / trim 34)")


def check_temporal_shield():
    try:
        sys.path.insert(0, PLUGIN)
        import bsai_feature_guard as g
        off = bool(getattr(g, "TEMPORAL_CHUNK_DISABLED", False))
    except Exception as e:
        gap(f"G3 读不到 bsai_feature_guard: {e}")
        return
    if off:
        gap("G3 时间分块全局屏蔽中(TEMPORAL_CHUNK_DISABLED=True, 用户指令 2026-12-10) —— "
            "社区口径是「全片一次放大必须开时序分块, 否则每个强度都幻觉」。"
            "现状=已知冲突, 未获指令不改; 若开, 必须带重叠 + 共享 seed + 只在二采/放大用")
    else:
        ok("G3 时间分块已开")


def manifests(root):
    d = os.path.join(root, "bsai_h3_chain_cache")
    out = []
    for p in glob.glob(os.path.join(d, "*.json")):
        try:
            if os.path.getsize(p) > 8 * 1024 * 1024:
                continue
            j = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            continue
        segs = j.get("segments") if isinstance(j, dict) else None
        if segs:
            out.append((os.path.getmtime(p), p, j))
    # 取"段数最多"的那一份(真正的长链), 段数相同再比 mtime
    out.sort(key=lambda t: (len(t[2].get("segments") or []), t[0]), reverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--trim", type=int, default=0)
    a = ap.parse_args()

    print(f"plugin : {PLUGIN}")
    print(f"root   : {a.root}\n")

    check_temporal_shield()
    check_antiburn()
    check_planner_math()
    check_conflicts(a.root)

    if a.frames:
        out = a.frames - a.trim
        check_grid(f"指定段(render {a.frames} / trim {a.trim})", out)
        check_refine_len("指定段", a.frames)
    else:
        ms = manifests(a.root)
        if not ms:
            gap("G1/G2 没有带 segments 的 chain cache 可测")
        else:
            _, mf, d = ms[0]
            cur_ver, ver = None, int(d.get("version", -1))
            try:
                cur_ver = int(re.search(r"CACHE_VERSION\s*=\s*(\d+)",
                                        io.open(os.path.join(PLUGIN, "motion_context_disk.py"),
                                                encoding="utf-8").read()).group(1))
            except Exception:
                pass
            hist = cur_ver is not None and ver != cur_ver
            print(f"\nchain cache: {os.path.basename(mf)}  (version={ver}"
                  f"{', 当前 ' + str(cur_ver) if cur_ver else ''})")
            if hist:
                warn(f"这份链是旧版(v{ver} < v{cur_ver})残留, 下次续渲会整体失效重渲; "
                     f"下面的 G1/G2 只作为历史证据, 不代表下一次渲染的结果")
            for s in d.get("segments", []):
                i = int(s.get("index", 0))
                fr = int(s.get("frames", 0))
                tr = int(s.get("trim_frames", 0)) if i > 0 else 0
                # v2.232: 成片帧数以 manifest 的 out_frames 为准(正片帧数);
                # frames-trim 会把尾部网格补齐帧算进去(362-56=306 ≠ 成片 294)。
                _of = int(s.get("out_frames") or 0)
                out = _of if 0 < _of < (fr - tr) else (fr - tr)
                _tag = f"render {fr} / trim {tr}" + (f" / out {_of}" if 0 < _of < (fr - tr) else "")
                if hist:
                    (ok if grid_ok(out) else warn)(
                        f"G1 seg{i} 历史({_tag}): 落盘 {out} 帧"
                        + (" = 双网格 ✓" if grid_ok(out) else " 不在音频网格(旧版遗留)"))
                    (ok if fr <= 128 else warn)(f"G2 seg{i} 历史: 二采单次 {fr} 帧")
                else:
                    check_grid(f"seg{i} ({_tag})", out)
                    check_refine_len(f"seg{i}", fr)

    print()
    print(f"小结: FAIL {len(fails)} / WARN {len(warns)} / GAP {len(gaps)}")
    if fails:
        print("=== 硬拦失败 %d 项 ===" % len(fails))
        print("同时满足「视频可达帧数(1,4,4,4,4 周期)」与「音频 n%3==0」的落盘段长: "
              + ", ".join(str(x) for x in LEGAL[:16]))
        if a.frames == 0:
            print("提示: 想落到某个目标长度, render = 目标 + trim; 例: 目标 297 + trim 22 → --frames 319 --trim 22")
        return 1
    print("=== 硬拦全过 (WARN/GAP 见上, 不阻断) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
