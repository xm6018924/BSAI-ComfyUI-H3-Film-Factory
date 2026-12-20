# -*- coding: utf-8 -*-
"""H3LongVideo5 自检：5 种长视频续接语义 + 接线完整性（离线，不占 GPU）

判据分三层
----------
A. 换算口径：帧↔latent 行↔audio tick 必须与本厂 v14.241/v14.583 段头锁同源
   （3.4 帧/行、5/3 tick/帧，39 帧 -> 11 行 / 62 tick）
B. 掩码语义：hard_av 全锁 / soft_av 音频半余弦羽化 / guide22 不锁 / cut 全放开
C. 接线：后端枚举、EN2ZH、分支、全局复位、三个深水区钩子、前端六表逐字一致

用法:  python tools/check_long_video_boundary.py
退出码 0 = 全绿
"""

import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
EXT = os.path.join(PLUGIN, "extender.py")
JS = os.path.join(PLUGIN, "web", "extender.js")

if PLUGIN not in sys.path:
    sys.path.insert(0, PLUGIN)

ok = True
fails = []


def check(name, cond, detail=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {detail}" if (detail and not cond) else ""))
    if not cond:
        ok = False
        fails.append(name)


TIERS = [
    ("LongVideo Inherit Chain (latent carry 22f)", "长视频·继承链路（latent 直承）", "inherit"),
    ("LongVideo Visual Cut (0f, chain reset)", "长视频·视觉切换（0帧换场）", "cut"),
    ("LongVideo Guide 22 (camera change)", "长视频·引导22帧（换机位）", "guide22"),
    ("LongVideo Hard AV 39 (locked A/V seam)", "长视频·硬衔接39帧（锁音画）", "hard_av"),
    ("LongVideo Soft AV 39 (video exact, audio feather)", "长视频·软衔接39帧（画面锁死·音频羽化）", "soft_av"),
]


def main():
    try:
        import bsai_h3_longvideo as lv
    except Exception as e:
        print(f"[FAIL] 无法导入 bsai_h3_longvideo: {e}")
        return 1

    # ── A. 换算口径 ───────────────────────────────────────────────
    check("A1 22 帧 -> 6 行 (20.4 帧, v14.241 口径)", lv.rows_for_frames(22) == 6,
          str(lv.rows_for_frames(22)))
    check("A2 39 帧 -> 11 行 (37.4 帧)", lv.rows_for_frames(39) == 11,
          str(lv.rows_for_frames(39)))
    check("A3 56 帧 -> 16 行", lv.rows_for_frames(56) == 16, str(lv.rows_for_frames(56)))
    check("A4 90 帧 -> 26 行", lv.rows_for_frames(90) == 26, str(lv.rows_for_frames(90)))
    check("A5 11 行 -> 62 audio tick", lv.audio_ticks_for_rows(11) == 62,
          str(lv.audio_ticks_for_rows(11)))
    check("A6 39 帧 -> 65 audio tick (整点)", lv.audio_ticks_for_frames(39) == 65,
          str(lv.audio_ticks_for_frames(39)))
    check("A7 22 帧 audio tick 非整点(所以 AV 档不收 22)", lv.audio_ticks_for_frames(22) == 37,
          str(lv.audio_ticks_for_frames(22)))
    check("A8 AV 合法长度表 = 39/90/141/192/243", lv.AV_LEGAL == (39, 90, 141, 192, 243))
    check("A9 22 帧吸附到 AV -> 39 且报原因",
          lv.snap_av_frames(22) == (39, True)
          and bool(lv.legalize_pin(22, "hard_av")[1]))
    check("A10 56 帧在视频引导表上合法", lv.legalize_pin(56, "guide22") == (56, ""))

    # ── B. 掩码语义 ───────────────────────────────────────────────
    try:
        import torch
        mv = torch.ones((1, 1, 20, 2, 2))
        # 音频掩码两种真实布局都要过: 老式 (B,C,T) 与实机 (B,C,2,N)。
        # 实机 dim2=2 是声道/vae 通道, 时间在后面 —— 旧实现按 shape[2] 取, 于是
        # "锁 62 tick" 实际只锁 2 行, 音频等于没锁(20261218 真机日志抓到)。
        aids = {"B,C,T": torch.ones((1, 1, 120)),
                "B,C,2,N": torch.ones((1, 1, 2, 420))}
        exp_lock = {"B,C,T": 66, "B,C,2,N": 231}   # round(11/20 * t_a)
        for nm, ma0 in aids.items():
            tl = exp_lock[nm]
            mv2, ma2, desc = lv.override_masks("hard_av", mv.clone(), ma0.clone(), 11)
            check(f"B1 hard_av 前 11 行 video 全锁 0.0 [{nm}]",
                  float(mv2[:, :, :11].max()) == 0.0 and float(mv2[:, :, 11:].min()) == 1.0)
            tdim = lv._audio_time(ma2)[1]
            head = ma2[tuple([slice(None)] * tdim + [slice(0, tl)])]
            after = ma2[tuple([slice(None)] * tdim + [slice(tl, None)])]
            check(f"B2 hard_av 音频前 {tl} 行(=55%时长) 锁 0、其后 1.0 [{nm}]",
                  float(head.max()) == 0.0 and float(after.min()) == 1.0)
            check(f"B3 hard_av 描述带语义标签 [{nm}]", "[LongVideo:hard_av]" in desc, desc)

            mv3, ma3, desc3 = lv.override_masks("soft_av", mv.clone(), ma0.clone(), 11)
            check(f"B4 soft_av 画面锁与 hard_av 一致 [{nm}]", float(mv3[:, :, :11].max()) == 0.0)
            fs = max(1, int(round(tl * lv.AUDIO_FEATHER_FRAC)))
            hd = tl - fs
            locked = ma3[tuple([slice(None)] * tdim + [slice(0, hd)])]
            _one = [0] * ma3.dim()
            _one[tdim] = slice(hd, tl)
            ramp = ma3[tuple(_one)].reshape(-1)
            tail = ma3[tuple([slice(None)] * tdim + [slice(tl, None)])]
            check(f"B5 soft_av 音频前 {hd} 行锁 0 [{nm}]", float(locked.max()) == 0.0)
            check(f"B6 soft_av 末 {fs} 行单调 0->1 [{nm}]",
                  bool(torch.all(ramp[1:] >= ramp[:-1]))
                  and abs(float(ramp[0])) < 0.05 and abs(float(ramp[-1]) - 1.0) < 0.05,
                  str([round(float(x), 3) for x in ramp]))
            check(f"B7 soft_av 羽化点之后仍为 1 [{nm}]", float(tail.min()) == 1.0)

            # 音频行数少于换算值时按比例截断(不越界、不整段锁死)
            _short = ma0.narrow(tdim, 0, 10).clone()
            _lexp = max(1, min(10, int(round(11 / 20 * 10))))
            mv7, ma7, d7 = lv.override_masks("hard_av", mv.clone(), _short, 11)
            _head7 = ma7[tuple([slice(None)] * tdim + [slice(0, _lexp)])]
            _tail7 = ma7[tuple([slice(None)] * tdim + [slice(_lexp, None)])]
            check(f"B11 音频仅 10 行时锁 {_lexp} 行且其余 1.0 [{nm}]",
                  float(_head7.max()) == 0.0 and float(_tail7.min()) == 1.0, d7)

        # B13-B15: 音频段头承接 —— 锁的行必须是上一段的**真实音频**, 不是本段随机噪声
        # (20261218 实测: 工厂从不搬 audio 尾, 段头锁锁的是噪声 → 段头爆音; 旧版锁满整段 → 全段噪音)
        aa_dst = torch.randn((1, 32, 2, 292))
        aa_src = torch.full((1, 32, 2, 292), 7.0)
        out_a = lv.seed_audio_head(aa_dst.clone(), aa_src.clone(), 11, 52)
        n_exp = max(1, int(round(11 / 52 * 292)))
        check(f"B13 音频段头取上一段尾 {n_exp} 行、其余不动",
              float(out_a[:, :, :, :n_exp].min()) > 6.9
              and float(out_a[:, :, :, n_exp:].max()) < 6.9, f"n={n_exp}")
        check("B14 无上一段音频时原样返回",
              bool(torch.equal(lv.seed_audio_head(aa_dst.clone(), None, 11, 52), aa_dst)))
        check("B15 通道数不符时拒绝改写(不猜)",
              bool(torch.equal(
                  lv.seed_audio_head(aa_dst.clone(), torch.full((1, 16, 2, 292), 7.0), 11, 52),
                  aa_dst)))

        mv4, ma4, _ = lv.override_masks("guide22", mv.clone(), aids["B,C,2,N"].clone(), 6)
        check("B8 guide22 段头不锁(全 1.0)", float(mv4.min()) == 1.0 and float(ma4.min()) == 1.0)
        mv5, ma5, _ = lv.override_masks("cut", torch.zeros((1, 1, 20, 2, 2)),
                                        aids["B,C,2,N"].clone(), 11)
        check("B9 cut 掩码全放开", float(mv5.min()) == 1.0 and float(ma5.min()) == 1.0)
        mv6, ma6, d6 = lv.override_masks("", mv.clone(), aids["B,C,T"].clone(), 11)
        check("B10 空语义不改掩码", float(mv6.min()) == 1.0 and d6 == "")

        # inherit 绝不能动掩码: 凸形锁是 extender 先算的, 这里再铺一遍会压成硬 0.0
        taper = torch.zeros((1, 1, 20, 2, 2))
        taper[:, :, 0] = 0.0
        taper[:, :, 1] = 0.3
        taper[:, :, 2] = 0.58
        taper[:, :, 3:] = 1.0
        mt = taper.clone()
        mt_a = torch.zeros((1, 1, 20))
        mt_a[:, :, 6:] = 1.0
        mv8, ma8, d8 = lv.override_masks("inherit", taper.clone(), mt_a.clone(), 11)
        check("B12 inherit 沿用工厂凸形锁(不改掩码)",
              abs(float(mv8[:, :, 1].max()) - 0.3) < 1e-6 and float(mv8[:, :, 3:].min()) == 1.0
              and float(mv8.min()) == 0.0 and float(ma8[:, :, 1].max()) == 0.0,
              str([round(float(x), 2) for x in mv8[0, 0, :, 0, 0]]))
    except ImportError:
        print("[SKIP] 未装 torch, 跳过掩码数值判据")

    # ── C. 接线完整性 ─────────────────────────────────────────────
    if not os.path.exists(EXT):
        check("C0 extender.py 存在", False, EXT)
        print(f"\n失败 {len(fails)} 项")
        return 1
    src = io.open(EXT, encoding="utf-8").read()

    # 枚举列表边界：optional["render_pipeline"] = ([...], {...})
    # 必须落在 '= (' 之后那个 '[' 里；取错 '[' 会把键名写成
    # optional["render_pipeline""LongVideo ..."] 这种——语法照样合法(AST 也能过),
    # 但 widget 名被改掉, 下拉里根本看不到新档, 所以 C1 必须按列表范围判。
    def _enum_span(txt):
        pos = txt.find('["render_pipeline"] = (')
        if pos < 0:
            pos = txt.find("['render_pipeline'] = (")
        if pos < 0:
            return None
        br = txt.find("[", txt.find("(", pos))
        if br < 0:
            return None
        depth, q, in_str, esc = 0, br, False, False
        while q < len(txt):
            c = txt[q]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "[":
                    depth += 1
                elif c == "]":
                    depth -= 1
                    if depth == 0:
                        return br, q
            q += 1
        return None

    span = _enum_span(src)
    check("C1 后端枚举键名完好 optional[\"render_pipeline\"] 且列表可定位", span is not None)
    enum_txt = src[span[0]:span[1]] if span else ""
    for en, zh, mode in TIERS:
        check(f"C1 枚举含 {en}", f'"{en}"' in enum_txt)
        check(f"C2 EN2ZH 映射 {zh}", f'"{en}": "{zh}"' in src)
        check(f"C3 分支字典含 {zh}", f'"{zh}": ("{mode}"' in src)
    check("C4 引擎导入块存在", "bsai_h3_longvideo" in src and "_lv = None" in src)
    check("C5 模块级默认 + extend 每轮复位",
          "_BSAI_LONGVIDEO_MODE = None" in src
          and "global _BSAI_LONGVIDEO_MODE, _BSAI_LONGVIDEO_CUT, _BSAI_LONGVIDEO_NOLOCK" in src
          and "_BSAI_LONGVIDEO_CUT = False" in src)
    check("C6 切场跳过 motion context", "not globals().get(\"_BSAI_LONGVIDEO_CUT\", False)" in src)
    check("C7 切场/引导跳过段头尾锁", "not globals().get(\"_BSAI_LONGVIDEO_NOLOCK\", False)" in src)
    check("C8 切场不缓存上一段 2x 尾", '"_BSAI_LONGVIDEO_CUT", False))' in src)
    check("C9 掩码改写钩子接在 noise_mask(_mv,_ma) 之前",
          'override_masks' in src
          and src.find("override_masks") < src.find('latent["noise_mask"] = comfy.nested_tensor.NestedTensor((_mv, _ma))'))
    check("C10 6+2 基线逐字复用", "scheduler = \"bsai6plus2_high\"" in src
          and "steps, refine_steps = 6, 2" in src
          and "_bsai_6plus2_split(model, tag=\"长视频续接\")" in src)
    check("C11 时间分块硬关", "_rp_no_temp_chunk = True" in src)
    check("C12 二采放大 x2.0 + align 32",
          "refine_upscale_factor = 2.0" in src and "refine_align_to = 32" in src)

    # ── D. 预设1 对齐（v2.205 起改「19 号干净口径」：lms 放大 + lcm 2 步）──────
    # 逐项取证：一采步数 6 / 二采 2 / 同一条 beta 8 步在 6 切开 / 一采 euler、
    # 二采 lcm / denoise 1.0 / shift 12-3 / latent 放大 x2.0(1920x1088) align32 /
    # 无 TST / 二采整帧不切块 / 放大器默认 lms 平滑放大(env 可回退 3D)。
    b62 = src
    check("D1 一采 6 步 / 二采 2 步", "steps, refine_steps = 6, 2" in b62)
    check("D2 两段共用 beta 8 步曲线(切点在 6)",
          "scheduler = \"bsai6plus2_high\"" in b62
          and "_BSAI6P2_SPLIT_STEP = 6" in b62
          and "_BSAI6P2_TOTAL_STEPS = 8" in b62)
    check("D3 一采 euler", "sampler_name = \"euler\"" in b62)
    check("D4 二采 euler(默认=工作流 #610，env BSAI_H3_6P2_LOW_SAMPLER=lcm 可回 19 号口径)",
          'os.environ.get("BSAI_H3_6P2_LOW_SAMPLER", "euler")' in b62)
    check("D5 一采 denoise 1.0", "denoise = 1.0" in b62)
    check("D6 shift 12/3", "shift_video, shift_audio = 12.0, 3.0" in b62)
    check("D7 二采整帧不切块(默认)", 'os.environ.get("BSAI_H3_6P2_WHOLEFRAME", "1")' in b62)
    check("D8 TST 默认关", 'os.environ.get("BSAI_H3_6P2_TST", "0")' in b62)
    check("D9 低噪腿严格 2 步(不再默认加密)",
          'os.environ.get("BSAI_H3_6P2_LOW_EXTRA", "0")' in b62)
    check("D10 放大器默认 lms 平滑放大(3D 保留可回退)",
          '"BSAI_H3_LONGVIDEO_UPSCALER"' in b62
          and 'h3_upscaler_lms_v0.1_fp32.safetensors' in b62)
    check("D11 fp32 3D 放大器仍在(env=3d 回退路径)", "minimax_h3_latent_upscaler_3d_fp32.pth" in b62)
    # v2.207: 预设①/预设② 二采步数硬锁 2 步 —— 任何来源(env 加密腿/外接 SIGMAS)都不得改。
    check("D12 预设①②二采步数硬锁 2 步",
          b62.count('globals()["_BSAI_6P2_LOCK_LOW_STEPS"] = 2') >= 3
          and 'globals()["_BSAI_6P2_LOCK_LOW_STEPS"] = None' in b62,
          "锁定点应覆盖 预设① / 预设② / 一镜到底双采高清 三处, 且每次入场清零")
    check("D13 切分函数认锁(加密腿被压掉 + 步数兜底重采样)",
          '_lock_low = globals().get("_BSAI_6P2_LOCK_LOW_STEPS")' in b62
          and "if _lock_low:\n        _lo_extra = 0" in b62
          and "重采样回" in b62)
    check("D14 预设①②忽略外接 SIGMAS(端口不再优先)",
          "🔒 预设① 锁定 2 步: 忽略外接 refine_sigmas" in b62
          and "🔒 预设② 锁定 2 步: 忽略外接 refine_sigmas" in b62)
    # v2.209: 预设① 一采 6 步硬锁 —— 一镜到底「单采无缝」(steps=8) 与 二采不重绘
    # (归一成 beta 8 步) 都不得盖过用户显式选的预设①。
    check("D15 预设①一采 6 步硬锁 + 末段最终钳制",
          'globals()["_BSAI_6P2_LOCK_HI_STEPS"] = 6' in b62
          and 'globals()["_BSAI_6P2_LOCK_HI_STEPS"] = None' in b62
          and "_lock_hi = globals().get(\"_BSAI_6P2_LOCK_HI_STEPS\")" in b62
          and "🔒 v2.209 预设① 一采硬锁 6 步" in b62,
          "需要: 预设① 分支写 6 / 入场清零 / 末段按锁钳回(在所有覆盖之后)")
    check("D16 一采钳制点在 one_shot 固定配方块之后",
          b62.find("🔒 v2.209 预设① 一采硬锁 6 步")
          > b62.find("v14.437 🎬 一镜到底内置固定配方已接管"),
          "钳制必须晚于 one_shot 配方覆盖, 否则会被改回 8 步")
    # v2.210: 一镜到底只开一采 -> 一采固定 20 步(绝对), 且优先级高于预设①。
    check("D17 一镜到底·单采固定 20 步(权威定义 + 绝对钳制 + 入场清零)",
          'steps, sampler_name, scheduler = 20, "euler", "beta"' in b62
          and 'globals()["_BSAI_ONE_SHOT_SINGLE_STEPS"] = 20' in b62
          and 'globals()["_BSAI_ONE_SHOT_SINGLE_STEPS"] = None' in b62
          and '_os_lock_steps = globals().get("_BSAI_ONE_SHOT_SINGLE_STEPS")' in b62
          and "🔒 v2.210 一镜到底·单采 固定 20 步" in b62,
          "需要: 单采分支写 20 / 入场清零 / 末段绝对钳制")
    check("D18 单采 20 步优先级高于预设① 6 步(预设① 主动让位)",
          "_lock_hi and _os_single_steps" in b62
          and "预设① 的 6+2 让位" in b62,
          "同时选预设① + one_shot 单采时必须跑 20 步, 不能拉回 6")
    check("D19 单采 20 步的配方不污染被让位的档",
          '_rec_key = ("一镜到底·单采 固定20步" if _os_lock_steps else _rp_mode)' in b62,
          "实跑值要记到单采自己的 key, 否则预设① 下次回填成 20 步/单采")
    # v2.211: 四预设再对齐 084 V3 工作流(编号1-4)
    check("D20 预设③/④ 对齐 V3 工作流(#663 denoise 0.55 / 一采 6 步 / ④ 切点保留 3+1)",
          'BSAI_H3_HD3_DENOISE", "0.55"' in b62
          and 'BSAI_H3_SELF31_TRANS", "3"' in b62
          and 'BSAI_H3_SELF31_FIRST_STEPS", "0"' in b62
          and "_sl_first = 6" in b62,
          "预设③ 二采 denoise=0.55、预设④ 一采 6 步(切点仍 3+1 以避开 2+2 重复档)")
    # v2.213: 一镜到底里选预设① 就按预设① 跑(6+2), 三条"劝改步数"的提示必须让位。
    check("D21 预设① 在手时不再劝提步/劝降步(三条提示被锁门控)",
          'elif _os_steps < 20 and globals().get("_BSAI_6P2_LOCK_HI_STEPS")' in b62
          and "v2.213 一镜到底·双采 + 预设①" in b62
          and "v2.213 预设① 口径" in b62
          and 'if _os_steps >= 20 and globals().get("_BSAI_ONE_SHOT_SINGLE_STEPS")' in b62
          and "v2.213 一镜到底·单采" in b62
          and b62.find("v2.213 一镜到底·双采 + 预设①") < b62.find("⚠️ v14.178 一镜到底·双采"),
          "需要: v14.178 提步警告 / v14.205 提步警告 / v14.185 劝降步 三处都被对应锁前置拦下")
    # v2.214: 一镜到底下选了渲染管道 -> 管道说了算(内置固定配方整体让位)
    check("D22 一镜到底下所选渲染管道优先于内置固定配方",
          "if _rp_mode:\n            _rp_handled = True" in b62
          and "if one_shot_enabled and not _rp_mode:" in b62
          and "v2.214 一镜到底 + 所选渲染管道" in b62
          and "if one_shot_enabled and i == 0 and not _rp_mode:" in b62
          and "and not (one_shot_enabled and _rp_mode)" in b62,
          "需要: 管道分派不再被 one_shot 短路 / 固定配方按 not _rp_mode 跳过 / "
          "劝改提示与二采不重绘归一同样让位")

    if os.path.exists(JS):
        js = io.open(JS, encoding="utf-8").read()
        p = js.find('{ key: "render_pipeline"')
        m_end = re.search(r'\n\s*\{ key: "', js[p + 10:])
        end = (p + 10 + m_end.start()) if m_end else len(js)
        blob = js[p:end]
        check("C13 前端 cycle 含 5 档", all(f'"{en}"' in blob for en, _, _ in TIERS))
        check("C14 前端 cycleAliases 含 5 条中文别名",
              all(f'"{zh}": "{en}"' in blob for en, zh, _ in TIERS))
        op = js.find("const OPTIONS = {")
        oe = js.find("const ", op + 10)
        opt = js[op:oe]
        rp = opt.find("render_pipeline: [")
        rpblob = opt[rp:opt.find("]", rp)] if rp >= 0 else ""
        check("C15 OPTIONS 白名单含 5 档", all(f'"{en}"' in rpblob for en, _, _ in TIERS))
        ac = js.find("const ALIAS_CANON = {")
        aeb = js[ac:js.find("const ", ac + 10)] if ac >= 0 else ""
        check("C16 ALIAS_CANON 与 cycleAliases 同步 5 条",
              all(f'"{zh}": "{en}"' in aeb for en, zh, _ in TIERS))
        # 三表等长（少一条 tints 会 undefined）
        c0 = blob.find("cycle: [")
        labs = blob.find("cycleLabels: [")
        tint = blob.find("tints: [")
        if min(c0, labs, tint) >= 0:
            cyc_n = len(re.findall(r'"(?:[^"\\]|\\.)*"', blob[c0:blob.find("]", c0)]))
            lab_n = len(re.findall(r'"(?:[^"\\]|\\.)*"', blob[labs:blob.find("]", labs)]))
            tin_n = len(re.findall(r"color:\s*\"", blob[tint:blob.find("]", tint)]))
            check("C17 cycle / cycleLabels / tints 三表等长",
                  cyc_n == lab_n == tin_n, f"cycle={cyc_n} labels={lab_n} tints={tin_n}")
    else:
        check("C13 web/extender.js 存在", False, JS)

    print()
    if ok:
        print("全部通过：5 种长视频续接语义 + 6+2 基线 + 接线完整")
        return 0
    print(f"失败 {len(fails)} 项: {fails}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
