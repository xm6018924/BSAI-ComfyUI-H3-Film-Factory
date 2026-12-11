"""v2.175: 自动提词 —— 没有文案时, 从 lip_audio/lip_voice 的人声直接生成字幕。

使用场景
--------
分镜脚本里既没写卡片 Subtitle, 全局提示词里也没有「…上屏字幕:」块, 但用户
仍然想让字跟着歌/口播走。早先这种情况只能"没有可用文案 → 保留静态字幕"。

链路(实测于《走过世界每个角落》前 40s)
--------------------------------------
    lip_audio 波形
      → demucs htdemucs 分离人声 (唱歌必须分离: 不分离 SenseVoice 只出 12 个字)
      → whisper large-v3 转写 (自带段级时间戳; SenseVoice 对唱腔基本崩)
      → 段落 (start, end, text)
      → 写 SRT 草稿 → 直接上屏

为什么用 SRT
------------
whisper 给的是"一句一个片段 + 时间", 与用户手改字幕的习惯格式一致。所以第一次
跑完把草稿落到

    <ComfyUI>/output/bsai_subtitles/<owner>.srt

用户用记事本 / 剪映 / Premiere 都能改。**下次渲染检测到这份 SRT 就直接按它的
时间和文本上屏, 不再跑 ASR** —— 改 srt 就是改字幕, 不用碰脚本。

开关(环境变量)
--------------
  BSAI_H3_SUBTITLE_ASR=0        关闭自动提词(默认 1, 只在"没有文案"时才触发)
  BSAI_H3_SUBTITLE_ASR_SPLIT=0  跳过人声分离(纯口播素材可关, 省几秒)
  BSAI_H3_SUBTITLE_ASR_MODEL    whisper 模型名(默认 large-v3)
  BSAI_H3_SUBTITLE_ASR_DEVICE   cuda / cpu(默认有卡就用卡)
  BSAI_H3_SUBTITLE_ASR_REDO=1   忽略已有 SRT, 强制重新提词
  BSAI_H3_SUBTITLE_ASR_LANG     whisper 语言(默认 zh)

显存
----
demucs 约 1.5GB + whisper large-v3 fp16 约 3GB, 且是先后跑、跑完即释放。必须在
渲染结束(Tela 子进程退出)之后调用 —— 渲染时 1088x1920 双采会占到 23.6/24.4GB。
"""

import os
import re
import time
from pathlib import Path

_ASR_ENV = "BSAI_H3_SUBTITLE_ASR"

_WHISPER_DIR = "whisper"          # models/stt/whisper
_MODEL_CACHE = {}


# ── 开关 ────────────────────────────────────────────────────────────────

def _env_flag(name, default=True):
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return bool(default)
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def enabled():
    return _env_flag(_ASR_ENV, True)


def force_redo():
    """设了 BSAI_H3_SUBTITLE_ASR_REDO=1 才忽略已有 SRT 强制重跑。"""
    return _env_flag("BSAI_H3_SUBTITLE_ASR_REDO", False)


# ── 路径 ────────────────────────────────────────────────────────────────

def _comfy_root():
    """插件在 <ComfyUI>/custom_nodes/<plugin>/, 输出目录在 <ComfyUI>/output/。"""
    return Path(__file__).resolve().parents[2]


def subtitle_dir():
    raw = str(os.environ.get("BSAI_H3_SUBTITLE_ASR_DIR") or "").strip()
    d = Path(raw) if raw else (_comfy_root() / "output" / "bsai_subtitles")
    d.mkdir(parents=True, exist_ok=True)
    return d


def srt_path(key):
    safe = re.sub(r"[^\w\-\.]+", "_", str(key or "subtitle")).strip("_") or "subtitle"
    return subtitle_dir() / (safe + ".srt")


def clips_path(key):
    """v2.178: 按分镜拆好的提词草稿, 给前端「导入到卡片」按钮读。"""
    safe = re.sub(r"[^\w\-\.]+", "_", str(key or "subtitle")).strip("_") or "subtitle"
    return subtitle_dir() / (safe + ".clips.json")


def write_clip_draft(key, segments, source="", srt=None):
    """把每段的提词文本落一份 JSON, 前端一键回填到对应卡片的 Subtitle 框。

    segments: [{"index": 0, "start": 0.2, "end": 19.9, "lines": ["句1", "句2"]}, ...]
    写入失败不影响出片（草稿只是给前端用的）。
    """
    try:
        import json as _json
        p = clips_path(key)
        payload = {
            "key": str(key),
            "source": str(source or ""),
            "srt": str(srt) if srt else str(srt_path(key)),
            "segments": [
                {
                    "index": int(s.get("index", 0)),
                    "start": round(float(s.get("start", 0.0)), 3),
                    "end": round(float(s.get("end", 0.0)), 3),
                    "text": "\n".join(str(x).strip() for x in (s.get("lines") or []) if str(x).strip()),
                    "lines": [str(x).strip() for x in (s.get("lines") or []) if str(x).strip()],
                }
                for s in (segments or [])
            ],
        }
        p.write_text(_json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[H3 Subtitle ASR] 分镜提词草稿已落盘: %s (%d 段)" % (p, len(payload["segments"])))
        return p
    except Exception as e:
        print("[H3 Subtitle ASR] 分镜提词草稿写入失败(不影响出片): %s: %s"
              % (type(e).__name__, e))
        return None


# ── SRT 读写 ────────────────────────────────────────────────────────────

def _fmt_ts(sec):
    ms = int(round(max(0.0, float(sec)) * 1000.0))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def _parse_ts(txt):
    m = re.match(r"\s*(\d+):(\d+):(\d+)[,.](\d+)", str(txt))
    if not m:
        return None
    return (int(m.group(1)) * 3600 + int(m.group(2)) * 60
            + int(m.group(3)) + int(m.group(4)) / 1000.0)


def write_srt(cues, path, header=None):
    """cues: [(start, end, text)]。header 写成纯注释行(解析时忽略)。"""
    lines = []
    if header:
        for h in str(header).splitlines():
            lines.append("# " + h.strip())
        if lines:
            lines.append("")
    for i, (a, b, t) in enumerate(cues, 1):
        lines.append(str(i))
        lines.append("%s --> %s" % (_fmt_ts(a), _fmt_ts(b)))
        lines.append(str(t).strip())
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")
    return Path(path)


_TS_LINE = re.compile(r"(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)")


def read_srt(path):
    """返回 [(start, end, text)]; 文件不存在或解析不出东西时返回 []。

    容忍: BOM、# 注释行、序号缺省、空行错乱、文本多行(用空格接起来)。
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
    except Exception:
        return []
    out = []
    cur = None
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _TS_LINE.search(s)
        if m:
            a = _parse_ts(m.group(1))
            b = _parse_ts(m.group(2))
            if a is None or b is None:
                cur = None
                continue
            cur = [a, max(b, a + 0.2), ""]
            out.append(cur)
            continue
        if cur is not None:
            if re.fullmatch(r"\d+", s):
                continue          # 下一条的序号
            cur[2] = (cur[2] + " " + s).strip()
    return [(round(a, 3), round(b, 3), t) for a, b, t in out if t.strip()]


# ── 音频重采样 (numpy 兜底, 有 torch 就用 torch) ────────────────────────

def _resample(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) == 0:
        return x
    try:
        import torch
        import torchaudio.functional as AF
        t = torch.from_numpy(x.astype("float32"))
        return AF.resample(t, int(sr_in), int(sr_out)).numpy()
    except Exception:
        import numpy as np
        n = int(round(len(x) * float(sr_out) / float(sr_in)))
        if n <= 0:
            return x[:0]
        xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
        xq = np.linspace(0.0, 1.0, num=n, endpoint=False)
        return np.interp(xq, xp, x).astype("float32")


def _device():
    raw = str(os.environ.get("BSAI_H3_SUBTITLE_ASR_DEVICE") or "").strip().lower()
    if raw:
        return raw
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ── 人声分离 (demucs) ──────────────────────────────────────────────────

def _load_demucs():
    """加载 htdemucs。权重已在本地 torch 缓存, 但 get_model 默认会去
    huggingface 拉 htdemucs.yaml 元数据 —— 断网机上实测白等 156s(5 次重试)。
    这里只在"加载这一瞬间"打开 HF 离线开关, 读完立刻还原, 不影响 ComfyUI
    里其它需要联网下载的节点。"""
    from demucs.pretrained import get_model

    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    prev = {k: os.environ.get(k) for k in keys}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        return get_model("htdemucs")
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _separate_vocals(wav, sr):
    """返回人声波形(同 sr)。任何失败都原样返回输入 —— 分离只是提升识别率。"""
    try:
        import torch
        from demucs.apply import apply_model
    except Exception as exc:
        print("[H3 Subtitle ASR] demucs 不可用(%s), 直接在原音频上转写" % exc)
        return wav, sr
    dev = _device()
    try:
        key = ("demucs",)
        model = _MODEL_CACHE.get(key)
        if model is None:
            t0 = time.time()
            model = _load_demucs()
            model.eval()
            _MODEL_CACHE[key] = model
            print("[H3 Subtitle ASR] demucs htdemucs 加载 %.1fs" % (time.time() - t0))
        model.to(dev)
        sr_m = int(getattr(model, "samplerate", 44100) or 44100)
        x = _resample(wav.astype("float32"), sr, sr_m)
        # htdemucs 的输入形状是 (batch, 2, N) —— 单声道必须复制成双声道,
        # 否则第一层卷积就报 "expected 2 channels, got 1"。
        ten = torch.from_numpy(x)[None, None].repeat(1, 2, 1).to(dev)
        t0 = time.time()
        with torch.no_grad():
            est = apply_model(model, ten, device=dev, progress=False)[0]
        names = list(getattr(model, "sources", []) or [])
        idx = names.index("vocals") if "vocals" in names else len(est) - 1
        voc = est[idx].mean(0).detach().cpu().numpy().astype("float32")
        print("[H3 Subtitle ASR] demucs 人声分离 %.1fs (源 %.1fs)" % (
            time.time() - t0, len(wav) / float(sr or 1)))
        model.cpu()
        try:
            import torch as _t
            if dev.startswith("cuda"):
                _t.cuda.empty_cache()
        except Exception:
            pass
        return _resample(voc, sr_m, sr), sr
    except Exception as exc:
        print("[H3 Subtitle ASR] 人声分离失败(%s), 退回原音频" % exc)
        return wav, sr


# ── whisper 转写 ───────────────────────────────────────────────────────

def _whisper(model_name=None):
    name = model_name or str(os.environ.get("BSAI_H3_SUBTITLE_ASR_MODEL")
                             or "large-v3").strip()
    key = ("whisper", name)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    import whisper
    root = _comfy_root() / "models" / "stt" / _WHISPER_DIR
    t0 = time.time()
    m = whisper.load_model(name, download_root=str(root), device=_device())
    _MODEL_CACHE[key] = m
    print("[H3 Subtitle ASR] whisper %s 加载 %.1fs (%s)" % (
        name, time.time() - t0, _device()))
    return m


def transcribe(wav, sr):
    """wav: 1D float32 mono numpy。返回 [(start, end, text)]。"""
    import numpy as np
    if wav is None or len(wav) == 0:
        return []
    split = _env_flag("BSAI_H3_SUBTITLE_ASR_SPLIT", True)
    if split:
        wav, sr = _separate_vocals(wav, sr)
    x = _resample(np.asarray(wav, dtype="float32"), sr, 16000)
    lang = str(os.environ.get("BSAI_H3_SUBTITLE_ASR_LANG") or "zh").strip() or None
    m = _whisper()
    t0 = time.time()
    res = m.transcribe(x, language=lang, fp16=(_device().startswith("cuda")),
                       condition_on_previous_text=False,
                       no_speech_threshold=0.55)
    print("[H3 Subtitle ASR] whisper 转写 %.1fs (音频 %.1fs, 语言 %s)" % (
        time.time() - t0, len(x) / 16000.0, lang))
    cues = []
    for seg in (res.get("segments") or []):
        text = str(seg.get("text") or "").strip()
        text = re.sub(r"^[\s、,，.。!！?？:：;；\-–—]+", "", text).strip()
        if not text:
            continue
        a = float(seg.get("start") or 0.0)
        b = float(seg.get("end") or 0.0)
        if b - a < 0.20:
            b = a + 0.20
        cues.append((round(a, 3), round(b, 3), text))
    del m
    _MODEL_CACHE.pop(("whisper", str(os.environ.get("BSAI_H3_SUBTITLE_ASR_MODEL")
                                     or "large-v3").strip()), None)
    try:
        import torch
        if _device().startswith("cuda"):
            torch.cuda.empty_cache()
    except Exception:
        pass
    return cues


# ── 对外主入口 ─────────────────────────────────────────────────────────

def cues_for(key, wav, sr, film_dur=None):
    """给 extender 用的统一入口: 先看 SRT, 没有再跑 ASR。

    返回 (cues, source)；cues 为 [(start, end, text)] 或 []。
      * 命中 SRT      -> source = "SRT 草稿(可手改)"
      * 新跑 ASR      -> source = "ASR 自动提词", 并落一份 SRT 供手改
    """
    if not enabled():
        return [], "关闭"
    srt = srt_path(key)
    if srt.exists() and not force_redo():
        cues = read_srt(srt)
        if cues:
            if film_dur:
                cues = [(a, min(b, film_dur), t) for a, b, t in cues if a < film_dur]
            print("[H3 Subtitle ASR] 使用已存在的 SRT: %s (%d 句)" % (srt, len(cues)))
            return cues, "SRT 草稿(可手改)"
        print("[H3 Subtitle ASR] SRT 存在但解析不出句子, 改为重新提词: %s" % srt)

    t0 = time.time()
    cues = transcribe(wav, sr)
    if not cues:
        print("[H3 Subtitle ASR] ⚠️ 没转写出任何句子(音频可能只有伴奏), 本次不上字幕")
        return [], "ASR 无结果"
    header = ("BSAI 自动提词草稿 —— 可直接改文本/时间, 下次渲染按这份 SRT 上屏, 不再跑 ASR。\n"
              "改完想重新提词: 删掉本文件, 或设 BSAI_H3_SUBTITLE_ASR_REDO=1。")
    try:
        write_srt(cues, srt, header=header)
        print("[H3 Subtitle ASR] 草稿已写入: %s (%d 句, 总 %.1fs)" % (
            srt, len(cues), time.time() - t0))
    except Exception as exc:
        print("[H3 Subtitle ASR] SRT 写入失败(%s), 本次仍按内存结果上屏" % exc)
    for (a, b, t) in cues[:40]:
        print("[H3 Subtitle ASR]   %6.2f-%6.2f  %s" % (a, b, t[:24]))
    return cues, "ASR 自动提词"