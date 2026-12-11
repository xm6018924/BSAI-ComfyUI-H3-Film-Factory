"""BSAI Film Factory 字幕烧录 (v2.140 / 2026-12-06)

背景：CLIP 卡片的 Subtitle 输入框从 v2.x 起只是把文本存进 clips_json，
后端从未消费 —— 出片自然没有字幕。本模块把每个 CLIP 的 subtitle 在
"出片阶段"用 ffmpeg drawtext 烧到画面上：

  * extender.py  per-clip mp4 落盘后 (output/bsai_clips/h3_clip_*.mp4)
  * motion_context_disk.py  committed preview 每段拼接前 / 最终导出 mux 后

为什么用 drawtext 而不是 PIL 逐帧画：所有出片路径最终都是一条 ffmpeg
命令，drawtext 挂在 filtergraph 上即可，不必改动 raw 帧管线（也就不影响
显存与帧率），并且 libfreetype/msyh 中文渲染已实测正常。

开关：环境变量 BSAI_H3_SUBTITLE_BURN=0 可整体关闭（默认开）。
字号：subtitle_font_size 按 544 高预览稿标定 → 实际像素 = size * H / 544，
      可用 BSAI_H3_SUBTITLE_SCALE 覆盖该系数。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import traceback
from pathlib import Path

_LOCK = threading.Lock()
_STATE = {"clips": [], "sig": "", "cues": [], "film_cues": [], "style": None}
# 幂等：同一文件 + 同一字幕签名只烧一次（防同一 clip 被两条出片路径重复烧）
_BURNED = {}
# v2.163: 逐句 cue 的幂等表（key = 文件 + cue 摘要）
_BURNED_CUES = {}


def _env_num(name, default):
    try:
        return type(default)(os.environ.get(name, default))
    except Exception:
        return default


def _enc_opts(crf, preset):
    crf = _env_num("BSAI_H3_SUBTITLE_CRF", int(crf))
    preset = str(os.environ.get("BSAI_H3_SUBTITLE_PRESET", preset) or preset)
    return int(crf), preset

_DEFAULT_FONTS = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "arial.ttf")
_FONT_CACHE = {}


# ── 基础工具 ──────────────────────────────────────────────────────────────

def _fonts_dir():
    return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def resolve_font(font_name):
    """字体名 → 绝对路径；找不到就按中文优先回退。结果缓存。"""
    key = str(font_name or "")
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cands = []
    if key:
        cands.append(key)
    cands.extend(_DEFAULT_FONTS)
    found = None
    for c in cands:
        p = Path(c)
        if not p.is_absolute():
            p = _fonts_dir() / c
        if p.is_file():
            found = str(p)
            break
    _FONT_CACHE[key] = found
    return found


def _hex_color(value, default=(255, 255, 255)):
    s = str(value or "").strip().lstrip("#")
    try:
        if len(s) == 6:
            return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
        if len(s) == 3:
            return tuple(int(c * 2, 16) for c in s)
    except Exception:
        pass
    return default


def _ff_color(rgb, alpha=None):
    # 兼容 "#RRGGBB"/"#RRGGBBAA"/"RRGGBB" 字符串（clips_json 手写颜色时不至于整段字幕崩掉）
    if isinstance(rgb, str):
        s = rgb.strip().lstrip("#")
        if len(s) == 8:
            try:
                if alpha is None:
                    alpha = int(s[6:8], 16) / 255.0
            except Exception:
                pass
            s = s[:6]
        if len(s) == 6:
            try:
                rgb = (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except Exception:
                rgb = (255, 255, 255)
        else:
            rgb = (255, 255, 255)
    try:
        r, g, b = list(rgb)[:3]
    except Exception:
        r, g, b = 255, 255, 255
    txt = "0x%02X%02X%02X" % (int(r), int(g), int(b))
    if alpha is not None:
        txt += "@%.3f" % float(alpha)
    return txt


def _escape_filter_path(path):
    """ffmpeg filter 参数里的路径：正斜杠 + 转义盘符冒号。"""
    p = str(path).replace("\\", "/")
    return p.replace(":", r"\:")


# ── clips_json → 字幕配置 ────────────────────────────────────────────────

def _cfg_from_clip(clip):
    if not isinstance(clip, dict):
        return None
    text = str(clip.get("subtitle") or "").strip()
    if not text:
        return None
    # 旧工作流里 subtitle_enabled 默认 False 且前端从没置真过；
    # 只要用户填了文本就视为要上字幕（显式关掉用 subtitle_enabled=False 且 auto 模式）。
    if clip.get("subtitle_enabled") is False and str(clip.get("subtitle_mode") or "").lower() == "manual":
        # 仍放行：文本存在即字幕存在（保持与用户直觉一致）
        pass
    return {
        "text": text,
        "font": str(clip.get("subtitle_font") or "msyh.ttc"),
        "size": int(clip.get("subtitle_font_size") or 24),
        "color": _hex_color(clip.get("subtitle_color")),
        "box": bool(clip.get("subtitle_box")),
        "box_color": _hex_color(clip.get("subtitle_box_color"), (0, 0, 0)),
        "box_width": int(clip.get("subtitle_box_width") or 2),
    }


def _normalize(clips):
    out = []
    for c in list(clips or []):
        out.append(_cfg_from_clip(c))
    return out


def _style_from_clip(clip):
    """v2.163: 只看样式字段（不看文本），给"文案来自提示词/别的卡片"的 cue 用。"""
    if not isinstance(clip, dict):
        return None
    keys = [k for k in clip.keys() if str(k).startswith("subtitle_") and k != "subtitle"]
    if not keys and not clip.get("subtitle_font"):
        return None
    return {
        "text": "",
        "font": str(clip.get("subtitle_font") or "msyh.ttc"),
        "size": int(clip.get("subtitle_font_size") or 24),
        "color": _hex_color(clip.get("subtitle_color")),
        "box": bool(clip.get("subtitle_box")),
        "box_color": _hex_color(clip.get("subtitle_box_color"), (0, 0, 0)),
        "box_width": int(clip.get("subtitle_box_width") or 2),
    }


def set_clips(clips):
    """extender 解析完 clips_json 后调用一次。返回字幕签名。"""
    cfgs = _normalize(clips)
    sig_src = json.dumps(cfgs, ensure_ascii=False, sort_keys=True)
    sig = hashlib.md5(sig_src.encode("utf-8")).hexdigest()[:12]
    style = None
    for c in list(clips or []):
        style = _style_from_clip(c)
        if style:
            break
    with _LOCK:
        _STATE["clips"] = cfgs
        _STATE["sig"] = sig
        _STATE["style"] = style
    n = sum(1 for c in cfgs if c)
    if n:
        print(f"[H3 Subtitle] v2.140 字幕已登记: {n}/{len(cfgs)} 段有文本, 签名={sig}")
    return sig


# ── v2.163 口播字幕轴（逐句 cue）─────────────────────────────────────────

def _norm_cues(cues):
    out = []
    for item in list(cues or []):
        seg = []
        for c in list(item or []):
            try:
                a, b, t = float(c[0]), float(c[1]), str(c[2])
            except Exception:
                continue
            if b - a > 0.02 and t.strip():
                seg.append([round(a, 3), round(b, 3), t])
        out.append(seg)
    return out


def set_cues(cues, film_cues=None):
    """登记逐句 cue：cues[clip] = [(start, end, text)]（段内本地时间）。"""
    cues = _norm_cues(cues)
    film = []
    for item in list(film_cues or []):
        try:
            film.append([int(item[0]), float(item[1]), float(item[2]), str(item[3])])
        except Exception:
            continue
    with _LOCK:
        _STATE["cues"] = cues
        _STATE["film_cues"] = film
    return sum(len(c) for c in cues)


def clear_cues():
    with _LOCK:
        _STATE["cues"] = []
        _STATE["film_cues"] = []


def cues_for(index):
    try:
        i = int(index)
    except Exception:
        return []
    with _LOCK:
        cues = _STATE["cues"]
    if 0 <= i < len(cues):
        return list(cues[i])
    return []


def film_cues():
    with _LOCK:
        return list(_STATE["film_cues"])


def has_cues():
    with _LOCK:
        return any(bool(c) for c in _STATE["cues"])


def _style_for(index):
    cfg = cfg_for(index)
    if cfg:
        return cfg
    with _LOCK:
        style = _STATE["style"]
    return dict(style) if style else None


def set_cfgs(cfgs, cues=None, film=None, style=None):
    """直接登记已经归一化的字幕配置（从链缓存 manifest 恢复用），
    v2.163 起同时恢复逐句 cue。"""
    cfgs = [c if isinstance(c, dict) else None for c in list(cfgs or [])]
    sig_src = json.dumps(cfgs, ensure_ascii=False, sort_keys=True)
    sig = hashlib.md5(sig_src.encode("utf-8")).hexdigest()[:12]
    with _LOCK:
        _STATE["clips"] = cfgs
        _STATE["sig"] = sig
        if cues is not None:
            _STATE["cues"] = _norm_cues(cues)
        if film is not None:
            film_n = []
            for item in list(film):
                try:
                    film_n.append([int(item[0]), float(item[1]), float(item[2]), str(item[3])])
                except Exception:
                    continue
            _STATE["film_cues"] = film_n
        if style is not None:
            _STATE["style"] = style
    return sig


def get_cfgs():
    with _LOCK:
        return list(_STATE["clips"])


def state_for_manifest():
    """供链缓存持久化：{sig, clips, cues, film_cues, style}。"""
    with _LOCK:
        return {
            "sig": _STATE["sig"],
            "clips": list(_STATE["clips"]),
            "cues": [list(c) for c in _STATE["cues"]],
            "film_cues": list(_STATE["film_cues"]),
            "style": _STATE["style"],
        }


def signature():
    with _LOCK:
        return _STATE["sig"]


def cfg_for(index):
    try:
        i = int(index)
    except Exception:
        return None
    with _LOCK:
        clips = _STATE["clips"]
    if 0 <= i < len(clips):
        return clips[i]
    return None


def enabled():
    with _LOCK:
        return any(bool(c) for c in _STATE["clips"]) or any(
            bool(c) for c in _STATE["cues"]
        )


def _burn_disabled():
    return str(os.environ.get("BSAI_H3_SUBTITLE_BURN", "1")).strip().lower() in ("0", "false", "off", "no")


# ── 烧录 ────────────────────────────────────────────────────────────────

def _px_size(cfg, height):
    base = float(cfg.get("size") or 24)
    try:
        scale = float(os.environ.get("BSAI_H3_SUBTITLE_SCALE", "0") or 0)
    except Exception:
        scale = 0.0
    if scale <= 0:
        scale = 1.0 / 544.0
    return max(10, int(round(base * float(height) * scale)))


def _em_width(ch):
    o = ord(ch)
    if 0x20 <= o <= 0x7E:
        return 0.55
    return 1.0


def _text_em(text):
    return sum(_em_width(c) for c in str(text or ""))


_CUT_PUNCT = "，。！？、；：,.!?;:）」』】"


def _wrap_em(text, limit):
    """按 em 宽度折行：中文可任意断，优先断在标点后，标点不单独起行。"""
    lines, cur, curw = [], "", 0.0
    for ch in text:
        w = _em_width(ch)
        # 标点允许"悬挂"最多 1 个字宽，避免句号/逗号被挤到单独一行又强行早断
        over = bool(cur) and (curw + w > limit + (1.0 if ch in _CUT_PUNCT else 0.0))
        if over:
            cut = -1
            for k in range(len(cur) - 1, -1, -1):
                if cur[k] in _CUT_PUNCT:
                    cut = k + 1
                    break
            # 断点必须至少用掉本行 80% 宽度，否则改用硬断，避免"短行浪费"
            if cut >= 2 and cut < len(cur) and _text_em(cur[:cut]) >= limit * 0.80:
                lines.append(cur[:cut])
                cur = cur[cut:]
                curw = _text_em(cur)
            else:
                lines.append(cur)
                cur, curw = "", 0.0
        cur += ch
        curw += w
    if cur:
        lines.append(cur)
    # 末行只剩一两个字（"能。"）时并回上一行，避免孤行
    if len(lines) >= 2 and _text_em(lines[-1]) < 3.0:
        merged = _text_em(lines[-2]) + _text_em(lines[-1])
        if merged <= limit * 1.08:
            lines[-2] += lines[-1]
            lines.pop()
    return lines or [text]


def _fit_lines(text, cfg, width, height):
    """按画宽把一句字幕排成 1~3 行（v2.170），返回 (px, 折行后的文本)。

    病根：drawtext 的 `x=(w-text_w)/2` 在 text_w > w 时算成负数，左右同时被画外
    裁掉 —— 实测 1088 宽、字号 24（/544 基准 = 85px）时，16 个全角字 = 1360px，
    开头一两个字直接被切（成片里"可真正能落地的…"变成了"真正能落地的…"）。
    做法：先按原字号看能否单行；否则依次按 2 行、3 行反算字号（字号只缩不放），
    取第一个能装下的行数；折完逐行校验，仍有过宽再微缩。任何文案都落在画面 90% 宽内。
    """
    text = str(text or "")
    if not text.strip() or not width:
        return _px_size(cfg, height), text
    px0 = _px_size(cfg, height)
    max_w = float(width) * 0.90
    total = _text_em(text)
    if total * px0 <= max_w:
        return px0, text
    px, lines = px0, _wrap_em(text, max_w / float(px0))
    # 字号下限：2 行不低于 72%；到 3 行时不再设下限（宁缩小也别堆成 5 行压画面）
    for rows, min_ratio in ((2, 0.72), (3, 0.0)):
        need = total / float(rows)
        # ×0.97 留出标点悬挂余量，避免"恰好卡在边界"多折一行
        cand = max(10, int(max_w / need * 0.97)) if need > 0 else px0
        cand = min(px0, cand)
        if cand < px0 * min_ratio:
            continue
        # 均衡折行：每行目标宽度取"本行配额"，避免 11 字/5 字这种一头沉的排版
        trial = _wrap_em(text, min(max_w / float(cand), need * 1.03))
        if len(trial) > rows:
            # 均衡配额装不下时不强求，退回按画宽贪心，取行数更少的那个
            alt = _wrap_em(text, max_w / float(cand))
            if len(alt) < len(trial):
                trial = alt
        px, lines = cand, trial
        if len(trial) <= rows:
            break
    limit = max_w / float(px)
    # 收敛：任何一行像素宽超出 max_w 就继续微缩字号并重折（最多 3 轮）
    for _ in range(3):
        longest = max(_text_em(l) for l in lines) if lines else 0.0
        if not longest or longest * px <= max_w * 0.99:
            break
        px = max(8, int(max_w / longest))
        lines = _wrap_em(text, max_w / float(px))
    return px, "\n".join(lines)


def _probe_size(ffmpeg, path):
    """返回 (w, h)；探测失败返回 (None, None)。ffprobe 缺失时用 ffmpeg -i 兜底。"""
    probe = str(Path(ffmpeg).with_name("ffprobe.exe")) if ffmpeg else "ffprobe"
    if not Path(probe).is_file():
        probe = "ffprobe"
    try:
        p = subprocess.run(
            [probe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        line = (p.stdout or "").strip().splitlines()[0]
        w, h = [int(x) for x in line.split(",")[:2]]
        if w and h:
            return w, h
    except Exception:
        pass
    try:
        import re as _re
        p = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True, timeout=30)
        m = _re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", p.stderr or "")
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None, None


def burn_file(ffmpeg, path, cfg, crf=16, preset="medium", keep_audio=True):
    """把 cfg['text'] 烧进 path（原地，先写临时文件再原子替换）。

    返回 True=已烧, False=跳过（无文本/开关关/文件不存在/失败）。
    """
    if _burn_disabled() or not cfg or not str(cfg.get("text") or "").strip():
        return False
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    _key = (str(path).lower(), signature(), str(cfg.get("text"))[:64])
    if _BURNED.get(_key) == path.stat().st_size:
        return False
    crf, preset = _enc_opts(crf, preset)
    if ffmpeg is None or not Path(ffmpeg).is_file():
        print(f"[H3 Subtitle] 跳过字幕: ffmpeg 不可用 ({ffmpeg})")
        return False

    w, h = _probe_size(ffmpeg, path)
    if not h:
        print(f"[H3 Subtitle] 跳过字幕: 探测不到分辨率 {path.name}")
        return False

    font_path = resolve_font(cfg.get("font"))
    if not font_path:
        print(f"[H3 Subtitle] 跳过字幕: 找不到字体 {cfg.get('font')}")
        return False

    # v2.170: 先按画宽折行，避免 text_w > w 时 x 变负、左右被裁
    px, fitted = _fit_lines(cfg["text"], cfg, w, h)
    margin = max(8, int(round(h * 0.05)))
    border = int(cfg.get("box_width") or 2)
    boxborder = max(6, int(round(px * 0.25 + border * 2)))

    tmp_dir = Path(tempfile.mkdtemp(prefix="bsai_sub_"))
    txt_file = tmp_dir / "sub.txt"
    try:
        # 纯 UTF-8 无 BOM；drawtext + expansion=none 下 % 按字面处理
        txt_file.write_text(fitted, encoding="utf-8")
        out_file = tmp_dir / ("out" + path.suffix)
        vf = (
            "drawtext=fontfile='{font}':textfile='sub.txt':expansion=none"
            ":fontsize={px}:fontcolor={color}:line_spacing={ls}"
            ":box={box}:boxcolor={boxcolor}:boxborderw={bb}"
            ":x=(w-text_w)/2:y=h-text_h-{margin}"
        ).format(
            font=_escape_filter_path(font_path),
            px=px,
            color=_ff_color(cfg.get("color"), 1.0),
            ls=max(2, int(px * 0.18)),
            box=1 if cfg.get("box") else 0,
            boxcolor=_ff_color(cfg.get("box_color"), 0.55),
            bb=boxborder,
            margin=margin,
        )
        cmd = [
            str(ffmpeg), "-y", "-v", "error",
            "-i", str(path),
            "-vf", vf,
            "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        cmd += (["-c:a", "copy"] if keep_audio else ["-an"])
        cmd += [str(out_file)]
        p = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, timeout=3600)
        if p.returncode != 0 or not out_file.is_file() or out_file.stat().st_size <= 0:
            err = (p.stderr or b"").decode("utf-8", "replace")[-500:]
            print(f"[H3 Subtitle] 烧字幕失败 {path.name}: rc={p.returncode} {err}")
            return False
        os.replace(str(out_file), str(path))
        try:
            _BURNED[_key] = path.stat().st_size
        except Exception:
            pass
        return True
    except Exception as e:
        print(f"[H3 Subtitle] 烧字幕异常 {path.name}: {type(e).__name__}: {e}")
        return False
    finally:
        try:
            for f in tmp_dir.iterdir():
                f.unlink()
            tmp_dir.rmdir()
        except Exception:
            pass


def burn_cues(ffmpeg, path, cues, cfg, crf=16, preset="medium", keep_audio=True):
    """v2.163: 把逐句 cue 烧进单个 clip（每条 cue 一个 drawtext + enable 时间窗）。

    cues: [(start, end, text), ...]，时间为该文件本地时间（秒）。
    """
    if _burn_disabled() or not cues or not cfg:
        return False
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    crf, preset = _enc_opts(crf, preset)
    if ffmpeg is None or not Path(ffmpeg).is_file():
        return False
    w, h = _probe_size(ffmpeg, path)
    if not h:
        return False
    font_path = resolve_font(cfg.get("font"))
    if not font_path:
        print(f"[H3 Subtitle] 跳过字幕: 找不到字体 {cfg.get('font')}")
        return False

    _ck = hashlib.md5(
        ("%d|%s" % (path.stat().st_size, json.dumps(cues, ensure_ascii=False))).encode("utf-8")
    ).hexdigest()[:12]
    _key = (str(path).lower(), _ck)
    if _BURNED_CUES.get(_key):
        return False

    tmp_dir = Path(tempfile.mkdtemp(prefix="bsai_subc_"))
    try:
        parts = []
        for n, item in enumerate(cues):
            start, end, text = float(item[0]), float(item[1]), str(item[2])
            if end - start <= 0.02 or not text.strip():
                continue
            txt_name = "cue_%03d.txt" % n
            px, fitted = _fit_lines(text, cfg, w, h)
            (tmp_dir / txt_name).write_text(fitted, encoding="utf-8")
            parts.append(
                _filter_for(cfg, h, txt_name, px)
                + ":enable='between(t,%.3f,%.3f)'" % (max(0.0, start), max(0.0, end))
            )
        if not parts:
            return False
        out_file = tmp_dir / ("out" + path.suffix)
        cmd = [
            str(ffmpeg), "-y", "-v", "error",
            "-i", str(path),
            "-vf", ",".join(parts),
            "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        cmd += (["-c:a", "copy"] if keep_audio else ["-an"])
        cmd += [str(out_file)]
        p = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, timeout=3600)
        if p.returncode != 0 or not out_file.is_file() or out_file.stat().st_size <= 0:
            err = (p.stderr or b"").decode("utf-8", "replace")[-500:]
            print(f"[H3 Subtitle] 口播字幕烧录失败 {path.name}: rc={p.returncode} {err}")
            return False
        os.replace(str(out_file), str(path))
        _BURNED_CUES[_key] = True
        print(f"[H3 Subtitle] v2.163 口播字幕已烧 {path.name}: {len(parts)} 条 cue")
        return True
    except Exception as e:
        tb = traceback.format_exc().strip().splitlines()[-3:]
        print(f"[H3 Subtitle] 口播字幕异常 {path.name}: {type(e).__name__}: {e} | " + " / ".join(tb))
        return False
    finally:
        try:
            for f in tmp_dir.iterdir():
                f.unlink()
            tmp_dir.rmdir()
        except Exception:
            pass


def burn_for_index(ffmpeg, path, index, **kw):
    """按 clip 索引烧字幕。

    v2.163：该段有逐句 cue 时按时间轴烧，否则退回 v2.140 的整段静态字幕。
    """
    cues = cues_for(index)
    if cues:
        return burn_cues(ffmpeg, path, cues, _style_for(index), **kw)
    return burn_file(ffmpeg, path, cfg_for(index), **kw)


def burn_sequence(ffmpeg, paths, indices=None, **kw):
    """逐文件烧字幕（用于拼接前的分段文件）。返回成功条数。"""
    if _burn_disabled() or not enabled():
        return 0
    n = 0
    idxs = list(indices) if indices is not None else list(range(len(paths)))
    for p, i in zip(paths, idxs):
        if burn_for_index(ffmpeg, p, i, **kw):
            n += 1
    if n:
        print(f"[H3 Subtitle] v2.140 已烧录 {n} 段字幕")
    return n


def _filter_for(cfg, h, txt_name, px=None):
    px = int(px) if px else _px_size(cfg, h)
    margin = max(8, int(round(h * 0.05)))
    border = int(cfg.get("box_width") or 2)
    boxborder = max(6, int(round(px * 0.25 + border * 2)))
    return (
        "drawtext=fontfile='{font}':textfile='{txt}':expansion=none"
        ":fontsize={px}:fontcolor={color}:line_spacing={ls}"
        ":box={box}:boxcolor={boxcolor}:boxborderw={bb}"
        ":x=(w-text_w)/2:y=h-text_h-{margin}"
    ).format(
        font=_escape_filter_path(resolve_font(cfg.get("font"))),
        txt=txt_name,
        px=px,
        color=_ff_color(cfg.get("color"), 1.0),
        ls=max(2, int(px * 0.18)),
        box=1 if cfg.get("box") else 0,
        boxcolor=_ff_color(cfg.get("box_color"), 0.55),
        bb=boxborder,
        margin=margin,
    )


def burn_timeline(ffmpeg, path, spans, crf=16, preset="medium", keep_audio=True):
    """整片单文件按时间轴烧多段字幕（全片合并导出用）。

    spans: [(clip_index, start_sec, end_sec), ...]，同一时间窗内只显示该段文本。
    """
    if _burn_disabled() or not enabled():
        return False
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0 or path.suffix.lower() != ".mp4":
        return False
    if ffmpeg is None or not Path(ffmpeg).is_file():
        return False
    w, h = _probe_size(ffmpeg, path)
    if not h:
        return False
    crf, preset = _enc_opts(crf, preset)

    tmp_dir = Path(tempfile.mkdtemp(prefix="bsai_subtl_"))
    try:
        parts = []
        # v2.163: 逐句 cue 优先（口播字幕轴同步），没有才回到逐段静态文本
        _fcues = film_cues()
        if _fcues:
            for n, (idx, start, end, text) in enumerate(_fcues):
                if float(end) - float(start) <= 0.02 or not str(text).strip():
                    continue
                cfg = _style_for(idx)
                if not cfg:
                    continue
                txt_name = "cue_%03d.txt" % n
                px, fitted = _fit_lines(text, cfg, w, h)
                (tmp_dir / txt_name).write_text(fitted, encoding="utf-8")
                parts.append(
                    _filter_for(cfg, h, txt_name, px)
                    + ":enable='between(t,%.3f,%.3f)'" % (max(0.0, start), max(0.0, end))
                )
            if parts:
                print(f"[H3 Subtitle] v2.163 整片按口播字幕轴烧录: {len(parts)} 条 cue")
        for n, item in enumerate(spans if not parts else []):
            idx, start, end = item[0], float(item[1]), float(item[2])
            cfg = cfg_for(idx)
            if not cfg:
                continue
            txt_name = "sub_%02d.txt" % n
            px, fitted = _fit_lines(cfg["text"], cfg, w, h)
            (tmp_dir / txt_name).write_text(fitted, encoding="utf-8")
            parts.append(
                _filter_for(cfg, h, txt_name, px)
                + ":enable='between(t,%.3f,%.3f)'" % (max(0.0, start), max(0.0, end))
            )
        if not parts:
            return False
        out_file = tmp_dir / "out.mp4"
        cmd = [
            str(ffmpeg), "-y", "-v", "error",
            "-i", str(path),
            "-vf", ",".join(parts),
            "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        cmd += (["-c:a", "copy"] if keep_audio else ["-an"])
        cmd += [str(out_file)]
        p = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, timeout=14400)
        if p.returncode != 0 or not out_file.is_file() or out_file.stat().st_size <= 0:
            err = (p.stderr or b"").decode("utf-8", "replace")[-500:]
            print(f"[H3 Subtitle] 整片字幕失败 {path.name}: rc={p.returncode} {err}")
            return False
        os.replace(str(out_file), str(path))
        print(f"[H3 Subtitle] v2.140 整片字幕已烧 ({len(parts)} 段) -> {path.name}")
        return True
    except Exception as e:
        print(f"[H3 Subtitle] 整片字幕异常 {path.name}: {type(e).__name__}: {e}")
        return False
    finally:
        try:
            for f in tmp_dir.iterdir():
                f.unlink()
            tmp_dir.rmdir()
        except Exception:
            pass
