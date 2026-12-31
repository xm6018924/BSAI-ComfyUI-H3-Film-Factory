# -*- coding: utf-8 -*-
"""渲染管道步数/标签自检 (v14.386 DMAD 8+2 / v14.387 ACC 8+4)。

为什么需要: 步数配方在两条代码路径里各写一份 ——
  ① `_rp_mode == "<中文内部值>"`(渲染管道下拉的正式入口)
  ② `speed_preset == "<中文内部值>"`(v14.170 以前旧工作流遗留的速度档值)
并且下拉标签是**英文**、内部值走 `_RENDER_PIPELINE_EN2ZH` 映射 —— 标签/映射/分支
三处任何一处对不上, 这一档就等于没接上(下拉选了也没反应)。本脚本一并守这三处。

判据:
  DMAD  : 两分支都是 steps 8 + refine 2; 旧 4+2 已清; shift 12/2; 强制 lcm
  ACC   : 英文标签在 combo 列表里; EN2ZH 映射到中文内部值; 该内部值有 elif 分支;
          步数 8+4; euler + simple; shift 12/3; 二采放大 x2.0; 提示禁叠第二个加速 LoRA
"""

import hashlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "extender.py")

ok = True
fails = []


def check(name, cond, detail=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + ((f"  -> {detail}" if detail else "") if not cond else ""))
    if not cond:
        ok = False
        fails.append(name)


def section(text, start_pat, span=2200):
    m = re.search(start_pat, text)
    if not m:
        return ""
    return text[m.start():m.start() + span]


def branch_body(src, zh):
    """定位某 _rp_mode 分支体, 兼容 `== "中文"` 与 `in ("中文", ...)` 两种写法。

    返回从分支条件到下一个 `elif _rp_mode` 之前的源码段; 找不到返回 ""。
    """
    # 写法一: elif _rp_mode == "中文"
    m1 = re.search(r'elif\s+_rp_mode\s*==\s*"' + re.escape(zh) + r'"', src)
    if m1:
        nxt = src.find("elif _rp_mode", m1.end())
        return src[m1.start(): nxt if nxt > 0 else len(src)]
    # 写法二: elif _rp_mode in ("中文", ...)
    m2 = re.search(r'elif\s+_rp_mode\s*in\s*\(([^)]*)\)', src)
    if m2 and '"' + zh + '"' in m2.group(1):
        nxt = src.find("elif _rp_mode", m2.end())
        return src[m2.start(): nxt if nxt > 0 else len(src)]
    return ""


def main():
    src = io.open(SRC, encoding="utf-8").read()

    # ── DMAD ────────────────────────────────────────────────────────────
    rp = section(src, r'e(?:l)?if _rp_mode == "DMAD-4步"')
    sp = section(src, r'e(?:l)?if speed_preset == "DMAD-4步"')

    check("DMAD: 渲染管道分支存在", bool(rp))
    check("DMAD: 旧速度档分支存在", bool(sp))

    for tag, seg in (("渲染管道", rp), ("旧速度档", sp)):
        check(f"DMAD {tag}: 一采 8 步 + 二采 2 步",
              "steps, refine_steps, tile_count, refine_denoise = 8, 2," in seg)
        check(f"DMAD {tag}: 旧 4+2 已清掉",
              not re.search(r"steps, refine_steps, tile_count, refine_denoise\s*=\s*4,\s*2,", seg))
        check(f"DMAD {tag}: shift 双轨迹仍是 12/2",
              "shift_video, shift_audio = 12.0, 2.0" in seg)
        check(f"DMAD {tag}: 采样器仍强制 lcm",
              'sampler_name = "lcm"' in seg)

    check("DMAD: 下拉标签保持不变(旧工作流兼容)",
          '"DMAD 4-step"' in src and '"DMAD-4步"' in src)

    # ── ACC ─────────────────────────────────────────────────────────────
    en = "ACC 8-step SelfLift Dual-Pass (8+4)"
    zh = "ACC 8步 SelfLift 双采 (8+4)"
    LABEL_JS = "ACC 8-Step SelfLift Dual-Pass (8+4)"

    check("ACC: 英文标签进了渲染管道 combo 列表",
          f'"{en}"' in src, en)
    check("ACC: EN2ZH 映射存在且指向中文内部值",
          f'"{en}": "{zh}"' in src, f'{en} -> {zh}')
    check("ACC: 中文内部值有对应的 elif 分支(否则下拉选了也没反应)",
          f'_rp_mode == "{zh}"' in src, zh)

    acc = section(src, rf'e(?:l)?if _rp_mode == "{re.escape(zh)}"')
    check("ACC: 一采 8 步 + 二采 4 步",
          "steps, refine_steps = 8, 4" in acc)
    check("ACC: 二采 denoise 0.45 / 分块 16 / overlap 128",
          "tile_count, refine_denoise = 16, 0.45" in acc
          and "tile_overlap = 128" in acc)
    check("ACC: 二采开启且 x2.0 放大(2K 直出)",
          "refine_enable = True" in acc
          and "refine_upscale_factor = 2.0" in acc
          and "refine_align_to = 32" in acc)
    check("ACC: euler + simple(8 步蒸馏契约)",
          'sampler_name = "euler"' in acc and 'scheduler = "simple"' in acc)
    check("ACC: shift 双轨迹 12/3",
          "shift_video, shift_audio = 12.0, 3.0" in acc)
    check("ACC: 一采 denoise = 1.0(全生成, 不是续描)",
          "denoise = 1.0" in acc)
    check("ACC: 明示禁叠第二个加速 LoRA",
          "不要再叠加第二个加速 LoRA" in acc)
    check("ACC: 明示 Ref2VA / FL2VA 两个权重的挂法",
          "Ref2VA-Acc-8Step" in acc and "FL2VA-Acc-8Step" in acc)

    # ── BSAI6+2 高低噪采样 (v14.401) ────────────────────────────────────
    # 用户口径: 一采 6 步同时作 SplitSigmas 切点, 二采 2 步; 两者相加 8 进
    # BasicScheduler(beta, denoise 1), 在 step=6 切成高噪 6 步 / 低噪 2 步,
    # 二采前 MinimaxH3LatentUpscaler3D 放大(放大不算步)。
    # 判据必须守住"两段来自同一条 8 步 beta 曲线"这一条 —— 一旦谁把一采改成
    # 独立的 6 步 beta, 切点 σ 就整体偏掉, 二采起点不再是 SplitSigmas 的切点。
    b62_en = "BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)"
    b62_zh = "BSAI6+2高低噪采样"

    # v14.595: BSAI level_match —— 采样沿用 6+2, 唯一增量 = 接缝逐区域 level_match 后处理。
    lm_en = "BSAI level_match"
    lm_zh = "BSAI level_match 逐区域接缝对齐"

    check("BSAI6+2: 英文标签进了渲染管道 combo 列表", f'"{b62_en}"' in src, b62_en)
    check("BSAI6+2: EN2ZH 映射存在", f'"{b62_en}": "{b62_zh}"' in src)
    check("BSAI6+2: 中文内部值有对应的 elif 分支", bool(branch_body(src, b62_zh)), b62_zh)

    # 该档注释较长, 窗口放宽到 6000 字符, 否则判据落在窗口外会假 FAIL(首次即此)。
    # v2.207: 预设①② 锁定 2 步的告警/回填分支把块内行数推长, 窗口放宽到 7000。
    b62 = branch_body(src, b62_zh)[:7000]
    check("BSAI6+2: 一采 6 步 + 二采 2 步", "steps, refine_steps = 6, 2" in b62)
    check("BSAI6+2: 一采走 8 步 beta 曲线的高噪段(切点在 6)",
          'scheduler = "bsai6plus2_high"' in b62)
    check("BSAI6+2: 二采 sigma 由同一条曲线切出并直送(refine_sigmas)",
          "_bsai_6plus2_split(" in b62 and "refine_sigmas = _b62_lo" in b62)
    check("BSAI6+2: 总 8 步 = 6+2, 放大不计步(denoise 1.0 全生成)",
          "denoise = 1.0" in b62 and "refine_upscale_factor = 2.0" in b62)
    check("BSAI6+2: 二采前 3D latent 放大 + align 32",
          "refine_align_to = 32" in b62 and "minimax_h3_latent_upscaler_3d_fp16" in b62)
    check("BSAI6+2: 两段采样器都是 euler(参考工作流 KSamplerSelect)",
          'refine_sampler' in b62 and 'BSAI_H3_6P2_LOW_SAMPLER' in b62
          and '"euler"' in b62 and 'sampler_name = "euler"' in b62)
    check("BSAI6+2: shift 双轨迹 12/3", "shift_video, shift_audio = 12.0, 3.0" in b62)
    check("BSAI6+2: 打开切分采样标志(免 denoise 夹取/免结构闸门)",
          "_FF_SPLIT_SIGMA_MODE = True" in b62)

    # 曲线本体: 8 步 beta 在 step=6 切开, 且一采/二采共用同一次计算
    check("BSAI6+2: 切分常量 = 8 总步 / 6 切点",
          "_BSAI6P2_TOTAL_STEPS = 8" in src and "_BSAI6P2_SPLIT_STEP = 6" in src)
    check("BSAI6+2: 切分函数用 beta 8 步一次算好再切(_bsai_6plus2_split)",
          "def _bsai_6plus2_split(" in src
          and 'calculate_sigmas(ms, "beta", _total)' in src)
    hi = section(src, r'str\(scheduler\) in \("bsai6plus2_high", "bsai6plus2_low"\)', span=700)
    check("BSAI6+2: _sigmas 支持高噪/低噪两个哨兵调度",
          "_hi62, _lo62 = _bsai_6plus2_split(" in hi
          and '"bsai6plus2_high"' in hi and '"bsai6plus2_low"' in hi)
    check("BSAI6+2: 二采内容锁的 denoise 夹取对该档让位",
          "_r_denoise > _FF_REFINE_LOCK_DENOISE" in src
          and "not (_FF_SPLIT_SIGMA_MODE" in src)
    check("BSAI6+2: 二采重绘下限抬高对该档让位",
          "_r_denoise < _FF_REFINE_FLOOR_DENOISE" in src
          and "not (_FF_SPLIT_SIGMA_MODE or _FF_REFINE_LOCK_EXEMPT)" in src)
    check("BSAI6+2: 结构相似度闸门对该档让位",
          "if _refine_base_snapshot is not None and not _FF_SPLIT_SIGMA_MODE:" in src
          or "if _refine_base_snapshot is not None and not (_FF_SPLIT_SIGMA_MODE or _prog_enabled):" in src)
    check("BSAI6+2: 每轮进入 extend 复位切分标志",
          "global _FF_SPLIT_SIGMA_MODE" in src and "_FF_SPLIT_SIGMA_MODE = False" in src)
    check("BSAI6+2: 二采 fallback 重跑仍走低噪段",
          '"bsai6plus2_low" if _FF_SPLIT_SIGMA_MODE else "beta"' in src)
    check("BSAI6+2: 时间分块对该档硬关(分块会逐段重加噪, 破坏续算)",
          "if _FF_SPLIT_SIGMA_MODE or _prog_enabled:" in src
          and "_use_temporal = False" in src
          and "_tc_override390 = False" in src)

    # ── Rhythm Music 音乐卡点节奏 (v14.402) ──────────────────────────────
    # 移植自《卡点舞蹈MV工作流 v1.45.2.json》: 采样段复用 BSAI6+2 的 6+2 高低噪
    # 切分(一采 6 步高噪 / 二采 2 步低噪尾段), 二采走截图2 的极速链路(3D 放大
    # fp32 权重); 另带 librosa 节拍分析 + 每段卡点指令前置注入。
    rh_en = "Rhythm Music"
    rh_zh = "音乐卡点节奏"
    check("Rhythm Music: 英文标签进了渲染管道 combo 列表", f'"{rh_en}"' in src, rh_en)
    check("Rhythm Music: EN2ZH 映射存在且指向中文内部值", f'"{rh_en}": "{rh_zh}"' in src, rh_en)
    check("Rhythm Music: 中文内部值有对应的 elif 分支", f'_rp_mode == "{rh_zh}"' in src, rh_zh)

    rh = section(src, rf'e(?:l)?if _rp_mode == "{re.escape(rh_zh)}"', span=6000)
    check("Rhythm Music: 一采 6 步 + 二采 2 步", "steps, refine_steps = 6, 2" in rh)
    check("Rhythm Music: 一采走 8 步 beta 曲线高噪段(切点在 6)",
          'scheduler = "bsai6plus2_high"' in rh)
    check("Rhythm Music: 二采 sigma 由同一条切分曲线切出并直送",
          "_bsai_6plus2_split(" in rh and "refine_sigmas = _rh_lo" in rh)
    check("Rhythm Music: denoise 1.0 全生成 + 二采 x2.0 align 32",
          "denoise = 1.0" in rh and "refine_upscale_factor = 2.0" in rh
          and "refine_align_to = 32" in rh)
    check("Rhythm Music: 两段采样器都是 euler",
          'refine_sampler = "euler"' in rh and "sampler_name = \"euler\"" in rh)
    check("Rhythm Music: shift 双轨迹 12/3", "shift_video, shift_audio = 12.0, 3.0" in rh)
    check("Rhythm Music: 打开切分采样标志(免 denoise 夹取/免结构闸门)",
          "_FF_SPLIT_SIGMA_MODE = True" in rh)
    check("Rhythm Music: 二采放大优先 fp32 权重(源 #606 minimax_h3_latent_upscaler_3d_fp32.pth)",
          "latent_upscaler_3d_fp32" in rh)
    check("Rhythm Music: 开启卡点注入标志", "_rhythm_cue_on = True" in rh)
    check("Rhythm Music: 后端卡点分析/构造辅助函数存在",
          "def _rhythm_analyze_audio(" in src and "def _rhythm_build_cue(" in src)

    # ── BSAI level_match 逐区域接缝对齐 (v14.595) ────────────────────────
    # 采样参数逐字沿用 6+2 高低噪采样; 唯一增量 = 成片接缝后处理追加逐区域
    # level_match 电平对齐。后端分支与 6+2 共用同一块(条件并入 in 元组)。
    check("level_match: 英文标签进了渲染管道 combo 列表", f'"{lm_en}"' in src, lm_en)
    check("level_match: EN2ZH 映射存在且指向中文内部值", f'"{lm_en}": "{lm_zh}"' in src, lm_en)
    lm_body = branch_body(src, lm_zh)
    check("level_match: 中文内部值在复用 6+2 的分支元组里", bool(lm_body), lm_zh)
    check("level_match: 采样沿用 6+2(一采 6 步 + 二采 2 步)",
          "steps, refine_steps = 6, 2" in lm_body)
    check("level_match: 一采走 8 步 beta 切分曲线(bsai6plus2_high)",
          'scheduler = "bsai6plus2_high"' in lm_body)
    check("level_match: 二采 x2.0 放大(沿用 6+2 配方)",
          "refine_upscale_factor = 2.0" in lm_body)
    check("level_match: 置接缝逐区域对齐标志(后端全局 + ram 句柄)",
          "_FF_SEAM_LEVEL_MATCH" in lm_body and "_mc_ram.SEAM_LEVEL_MATCH = True" in lm_body)
    check("level_match: 每轮 extend 复位后端标志与 ram 句柄",
          "_FF_SEAM_LEVEL_MATCH = False" in src and "_mc_ram.SEAM_LEVEL_MATCH = False" in src)

    ram_path = os.path.join(os.path.dirname(HERE), "motion_context_ram.py")
    disk_path = os.path.join(os.path.dirname(HERE), "motion_context_disk.py")
    recipe_path = os.path.join(os.path.dirname(HERE), "pipeline_recipes.json")
    if os.path.exists(ram_path):
        ram = io.open(ram_path, encoding="utf-8").read()
        check("level_match: ram 侧逐区域对齐函数 _level_match_segment 存在",
              "def _level_match_segment(" in ram)
        check("level_match: ram 模块开关 SEAM_LEVEL_MATCH 与网格/增益常量存在",
              "SEAM_LEVEL_MATCH = False" in ram
              and "_LEVEL_MATCH_CELLS = 12" in ram
              and "_LEVEL_MATCH_GAIN_RANGE = (0.8, 1.25)" in ram)
    else:
        check("level_match: motion_context_ram.py 存在", False, ram_path)
    if os.path.exists(disk_path):
        disk = io.open(disk_path, encoding="utf-8").read()
        check("level_match: disk 接缝校正经 ram 句柄读实时开关并接入精修",
              "_mc_ram" in disk and "SEAM_LEVEL_MATCH" in disk
              and "_level_match_segment(" in disk)
    else:
        check("level_match: motion_context_disk.py 存在", False, disk_path)
    if os.path.exists(recipe_path):
        import json
        recipe = json.load(io.open(recipe_path, encoding="utf-8"))
        check("level_match: recipe JSON 含同名条目且沿用 6+2 widgets",
              lm_en in recipe and recipe[lm_en]["widgets"].get("steps") == 6
              and recipe[lm_en]["widgets"].get("refine_steps") == 2
              and recipe[lm_en]["widgets"].get("scheduler") == "bsai6plus2_high",
              lm_en)
    else:
        check("level_match: pipeline_recipes.json 存在", False, recipe_path)

    # ── 共同前提 ────────────────────────────────────────────────────────
    # v14.389: 默认从「二采一律不重绘」翻成「二采一律重绘 + 内容锁」。
    check("二采重绘默认开(env 需显式 NO_REDRAW=1 才回到纯超分)",
          'os.environ.get("BSAI_H3_REFINE_NO_REDRAW", "0")' in src
          and 'os.environ.get("BSAI_H3_REFINE_REDRAW", "1")' in src)
    check("二采内容锁 denoise 上限常量存在(v14.393 默认 0.55)",
          'os.environ.get("BSAI_H3_REFINE_DENOISE_MAX", "0.55")' in src)
    check("二采重绘下限常量存在(v14.393 默认 0.45)",
          'os.environ.get("BSAI_H3_REFINE_DENOISE_MIN", "0.45")' in src)
    check("二采 sigma 走精确映射(denoise=真实起点 σ, v14.393)",
          '_FF_REFINE_SIGMA_EXACT' in src and '_sigmas_exact(model, "beta"' in src)
    check("二采内容闸门阈值常量存在",
          'os.environ.get("BSAI_H3_REFINE_CONTENT_MIN", "0.85")' in src)

    # ── v14.388: 4 步蒸馏档不许吃 ComfyUI 的等间距 simple 网格 ─────────
    # PDMD 4 步档曾强改 scheduler="simple" -> σ=[1.0,0.973,0.9231,0.8,0],
    # 与学生的训练边界 [1.0,0.7,0.4,0.15,0] 经 shift 12 映射出的
    # [1.0,0.96552,0.88889,0.67925,0] 不是同一条路线 -> 整段出纯噪声。
    i_pdmd = src.find('elif _rp_mode == "PDMD 4步 SelfLift 双采 (4+2)":')
    check("PDMD 4 步分支存在", i_pdmd > 0)
    if i_pdmd > 0:
        nxt = src.find("elif _rp_mode ==", i_pdmd + 10)
        body = src[i_pdmd:nxt]
        check("PDMD 4 步用训练边界调度(pdmd_manual)",
              'scheduler = "pdmd_manual"' in body)
        check("PDMD 4 步不再用 simple 等间距",
              'scheduler = "simple"' not in body)
        check("PDMD 训练边界常量 = [1.0,0.7,0.4,0.15,0] 的 timestep 写法",
              "_PDMD_H3_SIGMA_KNOTS = (1000.0, 700.0, 400.0, 150.0, 0.0)" in src)
    # 其余蒸馏档同理: 只要它们把 scheduler 钉成 simple, 就会重复这个坑。
    for _tag, _marker in (
        ("PIKA Flex 6+2", "pika_manual"),
        ("Viggle Remake", "_VIGGLE_REMAKE_SIGMAS"),
        ("HyperFlow Flash", "_HYPERFLOW_H3_SIGMAS"),
    ):
        check(f"{_tag} 仍走自己的固定 σ 曲线({_marker})", _marker in src)

    # ── 前端三张同序号表(cycle / cycleLabels / tints) ──────────────────
    # 后端加档而前端没跟 -> 下拉里选不到(v14.213 的坑); tints 少一条 ->
    # 最后一条档位画到它时 color 是 undefined(v14.387 顺手补的那个既存缺陷)。
    js_path = os.path.join(os.path.dirname(HERE), "web", "extender.js")
    if not os.path.exists(js_path):
        check("前端 web/extender.js 存在", False, js_path)
    else:
        js = io.open(js_path, encoding="utf-8").read()
        rp_pos = js.find('{ key: "render_pipeline"')
        check("前端: 找到 render_pipeline 的 QUICK_DEFS", rp_pos > 0)
        if rp_pos > 0:
            c_s = js.find("cycle: [", rp_pos); c_e = js.find("]", c_s)
            cyc = re.findall(r'"([^"]*)"', js[c_s:c_e])
            l_s = js.find("cycleLabels: [", rp_pos); l_e = js.find("]", l_s)
            labs = re.findall(r'"([^"]*)"', js[l_s:l_e])
            t_s = js.find("tints: [", rp_pos); t_e = js.find("]", t_s)
            tints = re.findall(r'color:\s*"([^"]+)"', js[t_s:t_e])

            check("前端 cycle / cycleLabels / tints 三表等长(色带表不许少条)",
                  len(cyc) == len(labs) == len(tints),
                  f"cycle={len(cyc)} labels={len(labs)} tints={len(tints)}")
            check("前端 cycle 含 ACC 且与后端同一序号(第 28 位)",
                  en in cyc and cyc.index(en) == 28, str(cyc.index(en) if en in cyc else -1))
            check("前端 cycleLabels 同序号有 ACC",
                  LABEL_JS in labs and labs.index(LABEL_JS) == cyc.index(en))
            check("前端 cycleAliases / ALIAS_CANON 都带 ACC 中文别名",
                  js.count(f'"ACC 8步 SelfLift 双采 (8+4)": "ACC 8-step SelfLift Dual-Pass (8+4)"') == 2,
                  str(js.count('"ACC 8步 SelfLift 双采 (8+4)"')))
            # 最新档追加在两张表的最末尾(不动既有档位序号)。
            # 长视频 5 档追加在末尾后, 末位不再固定是 level_match(两档都算合法末位)。
            # v2.219: 时序 4x 档追加在末尾, 末位集合再扩一个。
            # v2.323: 档63 Hourglass2K 追加在末尾, 末位集合再扩一个。
            _tail_en = (lm_en, "LongVideo Soft AV 39 (video exact, audio feather)",
                        "BSAI H3 Temporal Upscaler 4x (de-smear, 0.5MP -> 2.0x, exact 24fps)",
                        "BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)",
                        "BSAI-Arbor Tiled 2K Refine (4-tile spatial, sigma-descend, region redraw)",
                        "BSAI-Hourglass2K")
            _tail_lab = ("BSAI Level-Match (Seam Align)",
                         "LongVideo Soft AV 39 (audio feather)",
                         "BSAI H3 Temporal 4x (de-smear, 24fps)",
                         "TaoMate RefVSR-FIX (Region Fix)",
                         "Arbor Tiled 2K Refine (Tiled+Sig)",
                         "BSAI-Hourglass2K (Token Hourglass)")
            check("前端 cycle 末位是最新档(level_match / LongVideo 5 档) 且与后端同名",
                  bool(cyc) and cyc[-1] in _tail_en,
                  cyc[-1] if cyc else "")
            check("前端 cycleLabels 末位同序号同步",
                  bool(labs) and labs[-1] in _tail_lab,
                  labs[-1] if labs else "")
            check("前端 cycleAliases / ALIAS_CANON 都带 BSAI6+2 中文别名",
                  js.count('"BSAI6+2高低噪采样": "BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)"') == 2,
                  str(js.count('"BSAI6+2高低噪采样"')))
            check("前端 OPTIONS 白名单含 BSAI6+2(否则含新档的工作流会被静默回落)",
                  js.count('"BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)"') >= 4,
                  str(js.count('"BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)"')))
            check("前端 cycleAliases / ALIAS_CANON 都带 Rhythm Music 中文别名",
                  js.count(f'"{rh_zh}": "{rh_en}"') == 2,
                  str(js.count(rh_zh)))
            check("前端 OPTIONS 白名单含 Rhythm Music(否则含新档的工作流会被静默回落)",
                  js.count(f'"{rh_en}"') == 5,
                  str(js.count(f'"{rh_en}"')))
            # v14.595: BSAI level_match 档前端三表/别名/白名单同步。
            check("前端 cycle / OPTIONS 白名单含 BSAI level_match",
                  lm_en in cyc and js.count(f'"{lm_en}"') >= 4,
                  str(js.count(f'"{lm_en}"')))
            check("前端 cycleAliases / ALIAS_CANON 都带 level_match 中文别名",
                  js.count(f'"{lm_zh}": "{lm_en}"') == 2,
                  str(js.count(lm_zh)))

    # ── v2.219 「BSAI 时序4x放大」档 ────────────────────────────────────
    # Bilibili BV1WtmozTEMp: H3 的 3D VAE 时间压 4 倍, 高速动作被平均成拖影;
    # 解法 = 潜空间沿时间轴膨胀(插入 token 由 DeGhostTemporalBridge 生成)
    # + 只对高运动窗口裁切重绘(distilled 2 步) + 可选空间抛光 + 解码后按
    # hold_map 收回精确 24fps。本档: 每段渲染完就地修, 一采 0.5MP(960x544),
    # 空间 2.0x -> 1920x1088, 以用户手调参数做底。
    _tu_en = "BSAI H3 Temporal Upscaler 4x (de-smear, 0.5MP -> 2.0x, exact 24fps)"
    _tu_zh = "BSAI 时序4x放大 (0.5MP→2.0x 消拖影)"
    _tu_root = os.path.dirname(HERE)
    _tu_mod = os.path.join(_tu_root, "bsai_h3_temporal_upscale.py")
    check("v2.219: 后端枚举含时序4x档", f'"{_tu_en}"' in src)
    check("v2.219: 后端 EN2ZH 映射回中文内部值",
          f'"{_tu_en}":\n        "{_tu_zh}"' in src, "映射条目")
    check("v2.219: 派发链有该档 elif 分支",
          f'elif _rp_mode == "{_tu_zh}":' in src)
    check("v2.219: 档位下发 _FF_TEMPORAL_FIX_CFG 且关掉时间分块",
          'globals()["_FF_TEMPORAL_FIX_CFG"] = dict(' in src
          and "_rp_no_temp_chunk = True" in src)
    check("v2.219: 桥接模块 bsai_h3_temporal_upscale.py 存在", os.path.isfile(_tu_mod), _tu_mod)
    _tu_src = io.open(_tu_mod, encoding="utf-8").read() if os.path.isfile(_tu_mod) else ""
    check("v2.219: 桥接模块带 load_pack/apply/hold_starts/apply_hold_map",
          all(("def " + _n) in _tu_src
              for _n in ("load_pack(", "apply(", "hold_starts(", "apply_hold_map(")))
    check("v2.219: 一采画布 0.5MP 常量存在", "FIRST_PASS_MEGAPIXELS = 0.5" in _tu_src)
    check("v2.219: 采样钩子 _ff_temporal_sample_crop 已定义",
          "def _ff_temporal_sample_crop(" in src)
    check("v2.219: 段尾钩子写入 temporal_hold_map", 'out["temporal_hold_map"] = ' in src)
    check("v2.219: 段盘 join 透传 temporal_hold_map",
          "temporal_hold_map=_temporal_hold_map" in src)
    _mcd = io.open(os.path.join(_tu_root, "motion_context_disk.py"), encoding="utf-8").read()
    check("v2.219: 段落盘带 _apply_temporal_hold_map 还原器",
          "def _apply_temporal_hold_map(" in _mcd)
    check("v2.219: 段落盘 _append_segment/join 透传 temporal_hold_map",
          "def _append_segment(" in _mcd and "temporal_hold_map=None" in _mcd)
    check("v2.219: 成片解码各路径都做还原(>=6 处)",
          _mcd.count("_apply_temporal_hold_map(") >= 6, str(_mcd.count("_apply_temporal_hold_map(")))
    # v2.270 起时序4x档不再是末位(后面追加了局部修复档), 改为「同后端序号」判定。
    check("v2.219: 前端 cycle 含时序4x档", _tu_en in cyc, _tu_en if _tu_en in cyc else "")
    check("v2.219: 前端 cycleLabels 同序号同步",
          _tu_en in cyc and "BSAI H3 Temporal 4x (de-smear, 24fps)" in labs
          and labs.index("BSAI H3 Temporal 4x (de-smear, 24fps)") == cyc.index(_tu_en),
          str(labs.index("BSAI H3 Temporal 4x (de-smear, 24fps)")
              if "BSAI H3 Temporal 4x (de-smear, 24fps)" in labs else -1))
    check("v2.219: 前端 cycleAliases / ALIAS_CANON 都带中文别名",
          js.count(f'"{_tu_zh}": "{_tu_en}"') == 2, str(js.count(_tu_zh)))
    check("v2.219: 前端 OPTIONS 白名单含新档(否则工作流静默回落)",
          js.count(f'"{_tu_en}"') >= 4, str(js.count(f'"{_tu_en}"')))

    # ── v2.270 「BSAI-TaoMate局部修复」档 ────────────────────────────────
    # Bilibili BV1kNS3zGEjq《H3口播带货强力帮手-局部细节修复，产品细节更真实》+
    # 作者工作流 G:\Taomate局部修复\工作流\TaoMate-H3-细节修复.json
    # (ComfyUI-Arbor 的 Arbor_H3RegionRedraw 单节点契约: SAM3 文本跟踪 → 掩膜 →
    #  参考图 → 低噪区域重绘 → 贴回)。
    # 本档**不换生成配方**: 一采/二采/步数/采样器/画布全部按用户手动面板跑;
    # 唯一增量是段尾「SAM3 跟踪主体 → 主体潜空间窗口低噪重绘(σ0.5/0.324/0) +
    # TaoMate-RefVSR LoRA」, 掩膜外 denoise_mask=0 逐位不动。
    _rfx_en = "BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)"
    _rfx_zh = "BSAI-TaoMate局部修复 (SAM3追踪+低噪区域重绘)"
    _rfx_lab = "TaoMate RefVSR-FIX (Region Fix)"
    _rfx_root = os.path.dirname(HERE)
    _rfx_mod_path = os.path.join(_rfx_root, "bsai_h3_refvsr_fix.py")
    check("v2.270: 后端枚举含局部修复档", f'"{_rfx_en}"' in src)
    check("v2.270: 后端 EN2ZH 映射回中文内部值",
          f'"{_rfx_en}":\n        "{_rfx_zh}"' in src)
    check("v2.270: 派发链有该档 elif 分支", f'elif _rp_mode == "{_rfx_zh}":' in src)
    check("v2.270: 档位下发 _FF_REFVSR_FIX_CFG 且每轮复位",
          'globals()["_FF_REFVSR_FIX_CFG"] = _rfx._active_config()' in src
          and 'globals()["_FF_REFVSR_FIX_CFG"] = None' in src)
    check("v2.270: 段尾钩子调用 bsai_h3_refvsr_fix.apply( 且带 vae",
          "_rfx_mod.apply(" in src and "vae=vae," in src)
    check("v2.270: 桥接模块 bsai_h3_refvsr_fix.py 存在",
          os.path.isfile(_rfx_mod_path), _rfx_mod_path)
    _rfx_src = io.open(_rfx_mod_path, encoding="utf-8").read() if os.path.isfile(_rfx_mod_path) else ""
    check("v2.270: 桥接模块带 preflight/apply/_track_masks/summary_text",
          all(("def " + _n) in _rfx_src
              for _n in ("preflight(", "apply(", "_track_masks(", "summary_text(")))
    check("v2.270/v2.295: 低噪重绘曲线守教程起终点(0.5 → 0)且中间补结点(3 步)",
          '"sigmas": (0.5' in _rfx_src and "0.0)" in _rfx_src)
    check("v2.270: SAM3.1 multiplex 与 RefVSR LoRA 都走链式解析(换目录不写死)",
          "sam3.1_multiplex_fp16.safetensors" in _rfx_src
          and "TaoMate-RefVSR-1550-raw-PCA-r16.safetensors" in _rfx_src)
    check("v2.270: 音频成员锁定(重绘后取本段原始 latent 作为音频)",
          "out_members = [out_video] + list(members[1:])" in _rfx_src)
    check("v2.270: 只重绘主体窗口并原位贴回(不改 latent 几何/不断链)",
          "def _region_window(" in _rfx_src
          and "out_video[:, :, :, ly0:ly1, lx0:lx1] = " in _rfx_src)
    # v2.271: 掩膜改在 latent 空间手工混合 —— H3 的 AV NestedTensor 上 denoise_mask 不可靠,
    # 真机 clip1 (084 双加速, 243帧 960x544) 掩膜失效 → 整幅被 σ0.5 部分去噪, 出片全帧色块。
    check("v2.271: 重绘不再把掩膜交给 denoise_mask(改 latent 混合)",
          "def _sample_region(" in _rfx_src and "sub_samples, None," in _rfx_src)
    check("v2.271: 掩膜混合公式(base*(1-m) + fix*m)",
          "base_v * (1.0 - m) + fix_v * m" in _rfx_src)
    check("v2.271: 修坏了要有细节强度闸(宁可跳过不糊片)",
          "def _region_std(" in _rfx_src and "细节强度异常" in _rfx_src)
    # v2.272: 脚本内「@图N（精修）」/「<Picture N>（精修）」—— 只让被标注的参考图参与本段局部修复
    check("v2.272: 解析器认「@图N（精修）」标记",
          "def _ff_split_fix_ref_tags(" in src and "_FIX_REF_MARK_RE" in src)
    # v2.273: 分镜看板内部写法是 `<Picture N>`(085 期真机脚本就是这个形式),
    # 只认 `@图N` 会让标记漏判、标记文本还会被送进文本编码器。
    check("v2.273: 同时认「<Picture N>（精修）」写法",
          r'<Picture\s+(?P<en>\d{1,2})>' in src and 'm.group("en") or m.group("zh")' in src)
    check("v2.272: 标记只摘括号、图号标签原样保留进提示词",
          'return m.group("tag")' in src)
    check("v2.272: 精修参考图子集另编一份 conditioning",
          '_rfx_cfg_here["ref_conditioning"] = _rfx_cond2' in src
          and "_rfx_sub_items = [ref_items[_k] for _k in _rfx_keep]" in src)
    check("v2.272: 局部修复优先用子集条件(主采样不动)",
          '_pick_cond = cfg.get("ref_conditioning")' in _rfx_src)
    check("v2.272: 开关 BSAI_REFVSR_FIX_REF_TAGS 进口径表",
          "BSAI_REFVSR_FIX_REF_TAGS" in _rfx_src and '"ref_tag_pick": 1' in _rfx_src)
    check("v2.270: 缺件走「开工前报错」而不是静默降级",
          "开工前校验未通过" in src and "def preflight(" in _rfx_src)
    # v2.280: 真机 085 事故 —— 局部修复整段 218K tokens 直接跳过(一次没修), 且
    # 二采 OOM 掉回一采尺寸重跑导致出片 bicubic 拉糊。两处都按"窗口/几何"判, 不按整段判。
    check("v2.280: 局部修复按连通域拆窗(整段超预算不再直接跳过)",
          "def _region_windows(" in _rfx_src
          and "cv2.connectedComponentsWithStats" in _rfx_src
          and "改按连通域拆窗逐个重绘" in _rfx_src)
    check("v2.280: 逐窗重绘 + 窗口数上限进口径",
          'cfg.get("max_windows", 6)' in _rfx_src and '"max_windows": 6' in _rfx_src)
    check("v2.280: 二采 OOM 兜底优先保住放大几何(不再退回一采尺寸)",
          "_fb_upscaled" in src and "临时改走分块重绘以保住放大几何" in src)
    # v2.281: global 整帧二采的超大 tokens 安全线 —— 超了自动改分块, 不 OOM 就不掉兜底
    check("v2.281: global 二采超大 tokens 自动改分块(避免 OOM→拉糊)",
          "BSAI_H3_REFINE_GLOBAL_MAX_TOKENS" in src and "_global_over_cap" in src)
    # v2.282: 真机 085 二次复现 —— dynamic 模型豁免把 v14.199 的翻块决定撤掉, 整帧 873K 直接 OOM
    check("v2.282: 超线时撤销 dynamic 整帧豁免(不再白撞一次 OOM)",
          "_dyn_over_cap" in src and "撤销 dynamic 整帧豁免" in src
          and "BSAI_H3_REFINE_DYN_MAX_TOKENS" in src)
    check("v2.282: 二采 tokens 安全线判定每次二采都打日志",
          "二采 tokens 安全线: mem=" in src)
    check("v2.281: 自动改分块的触发条件不依赖面板空间分块开关",
          "_auto_tile_need" in src
          and "(_sp_tile_on and _r_call_tok > _r_gate_limit and refine_mem_mode != \"global\")" in src
          and "or _global_over_cap)" in src)
    # v2.316 起本档不再是末位(后面追加了 Arbor 分块2K精修档), 改为「同序号」判定。
    check("v2.270: 前端 cycle 含该档且序号与后端一致",
          bool(cyc) and _rfx_en in cyc, _rfx_en if _rfx_en in cyc else "")
    check("v2.270: 前端 cycleLabels 同序号同步",
          _rfx_en in cyc and _rfx_lab in labs
          and labs.index(_rfx_lab) == cyc.index(_rfx_en),
          str(labs.index(_rfx_lab) if _rfx_lab in labs else -1))
    check("v2.270: 前端 cycleAliases / ALIAS_CANON 都带中文别名",
          js.count(f'"{_rfx_zh}": "{_rfx_en}"') == 2, str(js.count(_rfx_zh)))
    check("v2.270: 前端 OPTIONS 白名单含新档(否则工作流静默回落)",
          js.count(f'"{_rfx_en}"') >= 4, str(js.count(f'"{_rfx_en}"')))
    try:
        _tun270 = io.open(os.path.join(_rfx_root, "pipeline_tunable.json"), encoding="utf-8").read()
    except Exception:
        _tun270 = ""
    check("v2.270: 进 tunable 白名单(面板优先: 本档不改用户采样参数)",
          _rfx_en in _tun270 and _rfx_zh in _tun270)

    # ── v2.316 「BSAI-Arbor分块2K精修」档（教程 BV1kNS3zGEjq 的另一半）────
    # Arbor_H3TiledRefine(空间分块二采) + Arbor_H3RegionRedraw(产品区低噪重绘)。
    # 档61 保留不动; 本档是"真锁"档(自包含配方, 不吃面板 2 步/0.45), 不进 tunable。
    _arb_en = "BSAI-Arbor Tiled 2K Refine (4-tile spatial, sigma-descend, region redraw)"
    _arb_zh = "BSAI-Arbor分块2K精修 (4块空间二采+σ递减+局部重绘)"
    _arb_lab = "Arbor Tiled 2K Refine (Tiled+Sig)"
    _arb_slice = ""
    _arb_i = src.find(f'elif _rp_mode == "{_arb_zh}":')
    if _arb_i >= 0:
        _arb_slice = src[_arb_i: _arb_i + 16000]
    check("v2.316: 后端枚举含分块2K精修档", f'"{_arb_en}"' in src)
    check("v2.316: 后端 EN2ZH 映射回中文内部值",
          f'"{_arb_en}":\n        "{_arb_zh}"' in src
          or f'"{_arb_en}":\n        "{_arb_zh}"' in src)
    check("v2.316: 派发链有该档 elif 分支", _arb_i >= 0)
    check("v2.324: 档内强制真空间分块(6 块 / overlap 128 / SpTile 开；"
          "4 块时单块 225k tokens 顶爆 24GB 换页空转, 每块 440–678s)",
          "tiled_refine = True" in _arb_slice
          and "tile_count = 6" in _arb_slice
          and "tile_overlap = 128" in _arb_slice
          and "spatial_tile_enable = True" in _arb_slice)
    check("v2.316: 二采 σ 递减曲线 0.62/0.44/0.26/0 且关掉高低噪切分标志",
          "[0.62, 0.44, 0.26, 0.0]" in _arb_slice
          and 'globals()["_FF_SPLIT_SIGMA_MODE"] = False' in _arb_slice)
    check("v2.317: 产品区走「高密度画布再采样」(自适应短边 512px / σ0.6 起点 / 参考图随窗)",
          '_rfx2_cfg["hd_resample_enable"] = 1' in _arb_slice
          and '_rfx2_cfg["hd_target_px"] = 512' in _arb_slice
          and '_rfx2_cfg["hd_sigmas"] = (0.6, 0.42, 0.24, 0.0)' in _arb_slice)
    check("v2.316: 复用档61 内核(产品区低噪重绘)且开工前校验权重",
          "_rfx2.preflight()" in _arb_slice
          and 'globals()["_FF_REFVSR_FIX_CFG"] = _rfx2._active_config()' in _arb_slice)
    check("v2.328: 标签像素贴片/段首产品卡关、产品区时间轴锁定开"
          "(真机 A/B: 面板贴片=贴纸+双层字, 整瓶插入=拉扁+白带; 锁定=产品区残差 -51%)",
          '_rfx2_cfg["label_paste_enable"] = 0' in _arb_slice
          and '_rfx2_cfg["label_card_enable"] = 0' in _arb_slice
          and '_rfx2_cfg["label_insert_enable"] = 0' in _arb_slice
          and '_rfx2_cfg["temporal_lock_enable"] = 1' in _arb_slice)
    # v2.329: 段内参考绑定 —— 真机 01:11 那条后半段被画成自造的蓝白渐变罐，根因是
    # 两支产品的参考图同进一个 conditioning；改成"按脚本时间段切片、每片只用该段那支"。
    check("v2.329: 档62 打开段内参考绑定(按脚本时间段切片的单品条件)",
          '_rfx2_cfg["seg_ref_bind_enable"] = 1' in _arb_slice)
    check("v2.329: 分段时间锚定解析器存在(先把 @图N 换成 <Picture N> 再解析)",
          "def _segment_ref_plan(" in src and "_segment_ref_plan(" in src)
    check("v2.329c: 段内条件正文摘掉不属于本段的产品 <Picture N>",
          "_seg_prompt = re.sub(" in src)
    check("v2.329: 高密度再采样按段切窗并逐片换条件"
          "(片不得跨段边界, 否则一片里两支产品又混回去)",
          "def _seg_cut_spans(" in _rfx_src and "def _seg_cond_for(" in _rfx_src
          and "seg_plan=(cfg.get(\"seg_ref_conds\") or _seg_plan_from_extender())" in _rfx_src)
    check("v2.316: 前端 cycle 含该档且与后端同名", _arb_en in cyc, "")
    check("v2.316: 前端 cycleLabels 同序号同步",
          _arb_en in cyc and _arb_lab in labs
          and labs.index(_arb_lab) == cyc.index(_arb_en),
          str(labs.index(_arb_lab) if _arb_lab in labs else -1))
    check("v2.316: 前端 cycleAliases / ALIAS_CANON 都带中文别名",
          js.count(f'"{_arb_zh}": "{_arb_en}"') == 2, str(js.count(_arb_zh)))
    check("v2.316: 前端 OPTIONS 白名单含新档(否则工作流静默回落)",
          js.count(f'"{_arb_en}"') >= 4, str(js.count(f'"{_arb_en}"')))
    check("v2.316: 不进 tunable 白名单(真锁档: 自包含配方不吃面板手调)",
          _arb_en not in _tun270 and _arb_zh not in _tun270)
    check("v2.316: 与档61 定位互不重复(档61 未改: 仍无 tiled_refine/spatial_tile_enable)",
          "_rfx.preflight()" in src and "tiled_refine = True" not in
          src[src.find('elif _rp_mode == "BSAI-TaoMate局部修复 (SAM3追踪+低噪区域重绘)":'):
              src.find(f'elif _rp_mode == "{_arb_zh}":')])
    # v2.321 (2026-12-30): 用户口径「2采最终出片必须是 1920x1088」—— 硬锁必须同时
    # 出现在档内(设置)、两处声明写入(压过推导/降级/后写)、以及入口复位(别的档不继承)。
    check("v2.321: 档62 设置二采出片尺寸硬锁 1920x1088",
          'globals()["_FF_OUTPUT_PX_LOCK"] = (1920, 1088)' in _arb_slice)
    check("v2.321: 入口每轮复位出片尺寸锁(别的档不继承横版尺寸)",
          'globals()["_FF_OUTPUT_PX_LOCK"] = None' in src)
    check("v2.321: 两处声明写入都按硬锁压一次(否则后写会覆盖回推导值)",
          src.count('globals().get("_FF_OUTPUT_PX_LOCK")') >= 2,
          str(src.count('globals().get("_FF_OUTPUT_PX_LOCK")')))

    # ── v2.220 第 60 档「声明输出 2.0x」根治 ─────────────────────────────
    # 真机 clip1 现场: latent 已经 34x60 -> 68x120(2.0x), 解码也真的出了
    # 1920x1088, 但 refine 全程关闭 -> v14.157 按「二采 x1.0」声明输出
    # 960x544, 被「输出重采样」bicubic 压回去, 2.0x 白算。
    check("v2.220: 档位分支声明空间倍率(_FF_TEMPORAL_DECL_SCALE)",
          'globals()["_FF_TEMPORAL_DECL_SCALE"] = float(' in src)
    check("v2.220: 声明倍率每轮复位(别的档不继承 2x)",
          'globals()["_FF_TEMPORAL_DECL_SCALE"] = None' in src)
    check("v2.220: 声明倍率并入 _decl_lat_f 且传给 _ff_declared_output_px",
          "_decl_lat_f = max(_decl_lat_f, _tdecl_scale)" in src
          and "                _decl_lat_f,\n" in src)
    # 数值口径: 960x544 x2.0, align=32 -> 1920x1088(与真机目标一致)
    def _snap(v, mult):
        return max(mult, int(round(float(v) / mult)) * mult)
    _v220_w = _snap(int(round(960 // 16 * 2.0)), 2) * 16
    _v220_h = _snap(int(round(544 // 16 * 2.0)), 2) * 16
    check("v2.220: 960x544 x2.0 声明像素 = 1920x1088",
          (_v220_w, _v220_h) == (1920, 1088), f"{_v220_w}x{_v220_h}")

    # ── v2.222 第 60 档「保存才生效」(save-gated) ────────────────────────
    # 用户 2026-12-22 口径: 选本档 → 默认 1采 6 步 euler/beta + 档内 2 步蒸馏 + 2.0x
    # (960x544 -> 1920x1088); 参数栏随手改(不点 💾保存)一律不生效; 保存了才按手调跑;
    # ↺恢复预设 清掉手调后又回到 6 步/2 步。预设必须永远记权威值, 不能被手调污染。
    import json as _json
    _tun_path = os.path.join(os.path.dirname(HERE), "pipeline_tunable.json")
    try:
        _tun_list = _json.load(io.open(_tun_path, encoding="utf-8")).get("tunable") or []
    except Exception as _e:
        _tun_list = []
        check("v2.222: pipeline_tunable.json 可读", False, str(_e))
    check("v2.222: 第 60 档进了 tunable 白名单(参数栏可编辑/不再打不可调)",
          any("时序4x" in str(x) for x in _tun_list), str(_tun_list))
    check("v2.222: save-gated 按档名判定",
          '_save_gated = (_rp_mode == "BSAI 时序4x放大 (0.5MP→2.0x 消拖影)")' in src)
    check("v2.222: 面板草稿分支被 save-gated 跳过(未保存不生效)",
          "elif _base and not one_shot_enabled and not _save_gated:" in src)
    check("v2.222: 草稿被忽略时打明确提示(不是静默)",
          "v2.222 ⏸ 第60档「时序4x放大」参数栏手改需点 💾保存 才生效" in src)
    check("v2.222: 无保存手调时强制权威配方 6 步 euler/beta + 二采关 + 2.0x",
          '_t4_auth = {' in src
          and 'steps, sampler_name, scheduler, denoise = 6, "euler", "beta", 1.0' in src
          and "refine_enable, refine_steps, refine_denoise = False, 0, 0.0" in src
          and "refine_upscale_factor = 2.0" in src)
    check("v2.222: 预设恒记权威值(手调另存, ↺恢复预设不被手调污染)",
          "tunable=True, widgets=dict(_t4_auth)" in src)
    check("v2.222: 保存过手调时按手调跑(不归一)且有日志",
          "if not _t4_user:" in src and "💾 第60档按已保存的手调参数跑" in src)
    _js221 = io.open(os.path.join(os.path.dirname(HERE), "web", "extender.js"), encoding="utf-8").read()
    check("v2.222: 前端副标提示本档需 💾保存 才生效",
          '"·需💾保存"' in _js221)
    # 预设文件本体: 不允许被手调污染成 8 步/simple 之类(实测发生过)
    try:
        _recs = _json.load(io.open(os.path.join(os.path.dirname(HERE), "pipeline_recipes.json"),
                                   encoding="utf-8"))
    except Exception:
        _recs = {}
    _t4_rec = _recs.get("BSAI 时序4x放大 (0.5MP→2.0x 消拖影)") or {}
    check("v2.222: 预设文件本档 = 6 步 euler/beta, 二采关, 2.0x",
          (int(_t4_rec.get("steps", -1)) == 6
           and str(_t4_rec.get("sampler_name")) == "euler"
           and str(_t4_rec.get("scheduler")) == "beta"
           and _t4_rec.get("refine_enable") is False
           and abs(float(_t4_rec.get("refine_upscale_factor", 0)) - 2.0) < 1e-6),
          _json.dumps(_t4_rec, ensure_ascii=False))

    # ── v2.223 三态口径：面板优先 / 真锁 / 保存才生效 ─────────────────────
    # 现场：锁定档 `_take` 里 `return cur`，而 cur 就是面板值 —— 分支没钉住的字段
    # 照面板跑，告警却说"已忽略"（23 档半钉死）。改成真驳回。
    check("v2.223: 三态助手 _ff_tier_mode 存在(panel/locked/save)",
          "def _ff_tier_mode(" in src and '"panel" if _ff_tunable(name) else "locked"' in src)
    check("v2.223: save 态用独立集合判定(中英双写法都认)",
          "_FF_SAVE_GATED_TIERS = {" in src and 'return "save"' in src)
    check("v2.223: 锁定档真驳回(不再 return cur 放过面板值)",
          '_ignored.append(f"{key} 面板 {wv} 已驳回→实跑 {auth} ({_why})")' in src
          and 'auth, _why = cur, "档位常量"' in src)
    check("v2.223: 驳回告警改口径(手改已驳回/按档位值跑)",
          "v2.223 ⛔ 该档为官方固定配方(不可调), 参数栏手改已驳回(按档位值跑)" in src)
    _tun223 = set(_tun_list or [])
    check("v2.223: 第 1 档 Sol-H3 默认档列为面板优先(它本来就靠手调)",
          ("Sol-H3 Self-Lift 双采 (默认)" in _tun223
           or "Sol-H3 Self-Lift Dual-Pass (default)" in _tun223), str(sorted(_tun223)))
    check("v2.223: 两个参数接口都回 mode 字段",
          src.count('"mode": _ff_tier_mode(name),') >= 2)
    _js223 = io.open(os.path.join(os.path.dirname(HERE), "web", "extender.js"), encoding="utf-8").read()
    check("v2.223: 前端副标按 mode 三态显示(可调/锁定/需💾保存)",
          'const modeHint = (curMode === "save") ? "·需💾保存"' in _js223)
    check("v2.223: 只有 save 档才提示未保存",
          'if (curMode === "save" && applied' in _js223)

    # ── v2.217 手动画布二采倍率放行 ──────────────────────────────────────
    # 用户 084 期取证: 面板 refine_upscale_factor=2.0、画布 manual 960x544，
    # 但 v14.422 倍率护栏把 factor 静默压成 1.0，二采退化成同分辨率重绘，
    # 出片停在一采 960x544(日志 11:22:17 "二采 factor 2.0 -> 1.0")。
    # 修法: _ff_is_draft_latent_pipeline 增加 manual 分支(目标 ≤2.2MP 才算草稿)，
    # 让 manual+factor>1 走草稿保护(保留倍率 + 3D upscaler + 原生 VAE 解码)。
    _dp_src = section(src, r"def _ff_is_draft_latent_pipeline\(\):", span=3000)
    _dp_src = _dp_src.split("_ff_draft_latent = _ff_is_draft_latent_pipeline()")[0]
    check("v2.217: 草稿判据函数里出现 manual 分支", 'str(resolution_mode) == "manual"' in _dp_src)
    check("v2.217: manual 分支用 2.2MP 上限守 4K 误放大",
          "2.2" in _dp_src and "_ff_tgt_mp" in _dp_src)
    check("v2.217: 放行/超 2K 各有一条明确日志(不再静默改倍率)",
          "v2.217 手动画布二采倍率放行" in src and "v2.217 手动画布目标超过 2K" in src)

    if _dp_src:
        import textwrap
        _body = textwrap.dedent(_dp_src)

        def _dp(resolution_mode, width, height, factor, megapixels=0.4,
                director=False, dff_first=0.0, dff_target=0.0):
            ns = {
                "_director_fast_active": director,
                "_dff_first_mp": dff_first,
                "_dff_target_mp": dff_target,
                "resolution_mode": resolution_mode,
                "width": width,
                "height": height,
                "refine_upscale_factor": factor,
                "megapixels": megapixels,
            }
            exec(compile(_body, "<draft-probe>", "exec"), ns)
            return bool(ns["_ff_is_draft_latent_pipeline"]())

        check("v2.217: manual 960x544 x2.0 -> 判为草稿(倍率放行, 出 1920x1088)",
              _dp("manual", 960, 544, 2.0) is True)
        check("v2.217: manual 960x544 x1.0 -> 不算草稿(不动原逻辑)",
              _dp("manual", 960, 544, 1.0) is False)
        check("v2.217: manual 1920x1088 x2.0 -> 目标 4K 不算草稿(仍降倍率自保)",
              _dp("manual", 1920, 1088, 2.0) is False)
        check("v2.217: auto + 0.4MP 预算 + x2.0 -> 仍按旧分支判草稿",
              _dp("auto_from_ref", 960, 544, 2.0, megapixels=0.4) is True)

        # ===== v2.225: 两处「声明输出尺寸」写入必须同口径 =====
        # 现场故障：第 60 档一采 960x544 real 2.0x 解码出 1920x1088，但 manifest 被
        # 第二处写入压回 960x544，解码端按 manifest 下采样 → 成片 960x544。
        _src = io.open(SRC, encoding="utf-8").read()
        _decl_blocks = []
        _pos = 0
        while True:
            _i = _src.find('manifest["declared_refine_factor"]', _pos)
            if _i < 0:
                break
            _decl_blocks.append(_src[max(0, _i - 1600):_i])
            _pos = _i + 1
        check("v2.225: 声明输出尺寸写入处 >= 2 处(存在覆盖风险, 必须同口径)",
              len(_decl_blocks) >= 2, f"实际 {len(_decl_blocks)} 处")
        _bad = [i for i, b in enumerate(_decl_blocks) if "_FF_TEMPORAL_DECL_SCALE" not in b]
        check("v2.225: 每处声明写入都并入档位内置空间倍率(_FF_TEMPORAL_DECL_SCALE)",
              not _bad, f"缺并入的处: {_bad}")
        check("v2.225: 第二处声明写入带诊断日志(便于真机取证)",
              "[H3 Extender] v2.225 第二处声明写入并入档位空间倍率" in _src)

        # ===== v2.229: 跨段锚帧(guide)越界治理 =====
        # 现场故障：clip2 起 conditioning 带跨段声音参考锚 resolved_frame_index=-1.8
        # （-voice_steps/FRAME_RESCALE，只带 audio_latent），节点包 remap 只认
        # 0..world_len-1 -> ValueError: H3 guide frame -1.8 is outside the 328-frame
        # source clip. -> 整段退回原始 latent，拖影修复等于没做。
        _bridge_path = os.path.join(HERE, "..", "bsai_h3_temporal_upscale.py")
        _br = io.open(_bridge_path, encoding="utf-8").read() if os.path.exists(_bridge_path) else ""
        check("v2.229: 桥接内核存在(锚帧治理落在这里)", bool(_br))
        check("v2.229: 实现 source_world_len(与包同口径 (T-2)//5*17+5)",
              "def source_world_len(" in _br and "// 5 * 17 + 5" in _br)
        check("v2.229: 实现 split_out_of_range_guides / restore_negative_guides",
              "def split_out_of_range_guides(" in _br
              and "def restore_negative_guides(" in _br)
        check("v2.229: 进包前用治理后的 conditioning(不是原始 conditioning)",
              "conditioning=_cond_dil," in _br,
              "apply() 必须把 _cond_dil 交给 MiniMaxH3TemporalUpscaler")
        check("v2.229: 负索引只摘「只带 audio_latent」的声音锚(视频锚夹到段界)",
              "_is_audio_only_guide(kf)" in _br)
        check("v2.229: 重锚倍率取帧 0 的膨胀率 starts[1]-starts[0]",
              "_starts[1] - _starts[0]" in _br,
              "写成 starts[0] 会把声音锚压到 0（starts[0] 恒为 0）")
        check("v2.229: Pass-3 空间放大仍用 cond_d(包在 spatial-only 也会 remap 负索引)",
              "_r3 = _args(" in _br and "conditioning=cond_d," in _br)
        check("v2.229: Pass-2 带锚采样失败时退回去锚 conditioning 重试",
              "_cond_p2 is cond_d" in _br and "改用去锚 conditioning 重试" in _br)
        check("v2.229: extender 停 LLM 引擎前先登记 sys.modules(根除 KeyError 跳过)",
              '_sys_ff.modules["bsai_strata_manager_for_ff"] = _m_ff' in _src
              and '_sys_ff.modules.pop("bsai_strata_manager_for_ff", None)' in _src)

        # ===== v2.323 档63「BSAI-Hourglass2K」沙漏二采自检 =====
        # 这一档的风险点与别的档不同: 它不是一个"换参数"的档, 而是把二采 MODEL
        # 挂上一层 token 合并补丁(vendor/h3_hourglass, 上游 GPL-3.0)。所以自检要卡:
        # ① 上游五个模块 + 人脸探针权重都在(缺一个就得整体跳过, 不能半挂);
        # ② 上游文件仍与 PROVENANCE 记录的哈希一致(没有被人手改过);
        # ③ 档位配方钉死成默认 6+2 同参(加速必须是单变量, 不许偷偷换曲线);
        # ④ 二采的每一处 guider 生成点都过适配层(漏一处 = 那条路径不加速还报"已挂载");
        # ⑤ 开关每轮复位(别的档不许继承合并 token 语义);
        # ⑥ 前端三表/白名单/别名/配方库同步。
        _hg_names = ("hourglass.py", "tokens.py", "sized_attention.py", "monitor.py", "dynamic.py")
        _hg_dir = os.path.join(HERE, "..", "vendor", "h3_hourglass")
        check("v2.323: Hourglass 上游五模块全部内置(缺一个就得整档跳过)",
              all(os.path.isfile(os.path.join(_hg_dir, n)) for n in _hg_names),
              str([n for n in _hg_names if not os.path.isfile(os.path.join(_hg_dir, n))]))
        check("v2.323: 人脸探针权重 face_probe.safetensors 内置",
              os.path.isfile(os.path.join(_hg_dir, "face_probe.safetensors")))
        check("v2.323: GPL-3.0 许可证全文随包分发",
              os.path.isfile(os.path.join(_hg_dir, "LICENSE")))
        try:
            _prov = json.load(io.open(os.path.join(_hg_dir, "PROVENANCE.json"), encoding="utf-8"))
            _prov_files = dict(_prov.get("vendored_files") or {})
        except Exception:
            _prov_files = {}
        _hash_bad = []
        for _n, _h in _prov_files.items():
            _fp = os.path.join(_hg_dir, _n)
            if not os.path.isfile(_fp):
                _hash_bad.append(_n + "(缺)")
                continue
            _d = hashlib.sha256(open(_fp, "rb").read()).hexdigest()
            if _d != _h:
                _hash_bad.append(_n)
        check("v2.323: vendor 文件哈希与 PROVENANCE 一致(上游原样, 未被人手改)",
              bool(_prov_files) and not _hash_bad, str(_hash_bad))
        _hg_src = io.open(os.path.join(HERE, "..", "bsai_h3_hourglass.py"), encoding="utf-8").read() \
            if os.path.isfile(os.path.join(HERE, "..", "bsai_h3_hourglass.py")) else ""
        check("v2.323: 适配层存在且能按文件加载 vendor 子包",
              'spec_from_file_location(_PKG_NAME' in _hg_src or "spec_from_file_location(_PKG_NAME" in _hg_src)
        check("v2.323: 适配层用 clone + set_model_patch_replace(dit/double_block) 挂载(不碰外部节点)",
              "model.clone()" in _hg_src and '"dit", "double_block"' in _hg_src)
        check("v2.323: 适配层带运行时画布守卫(非 64 整数倍退原生, 不抛错)",
              "class _CanvasGuard" in _hg_src and "extra[\"original_block\"](args)" in _hg_src)
        check("v2.323: 适配层挂 WrappersMP.DIFFUSION_MODEL(与上游节点同一接缝)",
              "WrappersMP.DIFFUSION_MODEL" in _hg_src and '"bsai_hourglass2k"' in _hg_src)
        check("v2.323: 后端枚举含 BSAI-Hourglass2K",
              '"BSAI-Hourglass2K"' in _src, "INPUT_TYPES render_pipeline 少这一项前端就选不到")
        check("v2.323: EN2ZH 恒等映射(英文档名就是内部值, 不走归一)",
              '"BSAI-Hourglass2K": "BSAI-Hourglass2K"' in _src)
        _hg_branch = 'elif _rp_mode == "BSAI-Hourglass2K":' in _src
        check("v2.323: 档位分支存在", _hg_branch)
        check("v2.323: 分支配方 = 默认 6+2 双采同参(加速必须是单变量)",
              _hg_branch and "steps, refine_steps = 6, 2" in _src
              and "refine_denoise = 0.45" in _src and "refine_upscale_factor = 2.0" in _src,
              "本档只许在二采挂沙漏, 采样曲线必须与默认双采一致, 否则速度账混进换曲线")
        check("v2.323: 分支不分块/不分时序段(合并后单次 token 已在健康区)",
              _hg_branch and "tiled_refine = False" in _src
              and "spatial_tile_enable = False" in _src and "_rp_no_temp_chunk = True" in _src)
        check("v2.323: 分支登记 _FF_HOURGLASS_CFG(质量预设 6/14 + face 9 + adaptive 16)",
              'globals()["_FF_HOURGLASS_CFG"] = {' in _src
              and '"first_blocks": _hg_first' in _src and '"last_blocks": _hg_last' in _src)
        check("v2.323: 开关每轮复位(别的档不继承合并 token 语义)",
              'globals()["_FF_HOURGLASS_CFG"] = None' in _src)
        check("v2.323: 二采 guider 全部过适配层(漏一处就有一条路径不加速)",
              _src.count("_BasicGuider(_ff_hourglass_refine(") >= 3
              and "_BasicGuider(_refine_model)" not in _src,
              "残留的 _BasicGuider(_refine_model) 条数=" + str(_src.count("_BasicGuider(_refine_model)")))
        check("v2.323: 适配层失败必须回退原模型(沙漏不许把渲染打成失败)",
              "按原生二采继续渲染" in _src)
        _hg_js = js if "js" in locals() else ""
        _hg_cyc = cyc if "cyc" in locals() else []
        _hg_labs = labs if "labs" in locals() else []
        try:
            _hg_recs = json.load(io.open(os.path.join(os.path.dirname(HERE), "pipeline_recipes.json"),
                                        encoding="utf-8"))
        except Exception:
            _hg_recs = {}
        check("v2.323: 配方库登记本档(6 步 euler/beta + 二采 2 步 0.45 + 2.0x)",
              bool(_hg_recs.get("BSAI-Hourglass2K"))
              and float((_hg_recs.get("BSAI-Hourglass2K") or {}).get("refine_denoise", 0)) == 0.45,
              "pipeline_recipes.json 缺条目会让参数栏显示'无预设'")
        # 本档是全新英文档名, 没有旧中文值 -> cycle 与 OPTIONS 各一条即可(共 2 条),
        # 不需要 ALIAS_CANON 里的旧值别名(别的档要 4 条是因为"键+值"各算一次)。
        check("v2.323: 前端 cycle / OPTIONS 白名单含本档",
              "BSAI-Hourglass2K" in _hg_cyc and _hg_js.count('"BSAI-Hourglass2K"') >= 2,
              str(_hg_js.count('"BSAI-Hourglass2K"')))
        check("v2.323: 前端 cycleLabels 同序号有本档",
              "BSAI-Hourglass2K (Token Hourglass)" in _hg_labs
              and _hg_labs.index("BSAI-Hourglass2K (Token Hourglass)") == _hg_cyc.index("BSAI-Hourglass2K"))

    print()
    if ok:
        print("全部通过 (v14.386 DMAD 8+2 / v14.387 ACC 8+4 / v14.388 PDMD 训练边界 / v14.389 二采重绘+内容锁 / v14.401 BSAI6+2 高低噪切分 / v14.402 Rhythm Music 卡点节奏 / v2.217 手动画布二采倍率 / v2.219 时序4x放大档 渲染管道自检)")
        return 0
    print(f"失败 {len(fails)} 项: {fails}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
