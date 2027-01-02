#!/usr/bin/env python3
"""Render BSAI-logo preview cards for the H3 fight-move template pack.

Cards follow the existing vfx_official convention: 512x512, deep-navy gradient,
faint white grid, gold inset frame, NO. number top-left, centered CN/EN title with
accent tag, category label bottom-left, round BSAI logo bottom-right.

Reads metadata from fight_templates.js (id / name / cn / tag), renders
web/previews/fight_<id>.png, and injects the `preview` field back into the JS.
"""

import os
import re
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # plugin root
JS_PATH = os.path.join(ROOT, "web", "js", "fight_templates.js")
PREV_DIR = os.path.join(ROOT, "web", "previews")

SIZE = 512
GOLD = (212, 168, 67)
NAVY_TOP = (10, 13, 35)
NAVY_BOT = (13, 31, 50)
WHITE = (245, 248, 255)
SUB = (201, 210, 230)

_WINDIR = os.environ.get("WINDIR", os.path.join(os.sep, "Windows"))
_FONT_CANDIDATES = {
    "bold": [os.path.join(_WINDIR, "Fonts", "msyhbd.ttc"), os.path.join(_WINDIR, "Fonts", "simhei.ttf")],
    "reg":  [os.path.join(_WINDIR, "Fonts", "msyh.ttc"), os.path.join(_WINDIR, "Fonts", "simhei.ttf")],
}
_FONT_CACHE = {}


def _font_path(kind):
    for p in _FONT_CANDIDATES[kind]:
        if os.path.exists(p):
            return p
    return None


def font(kind, size):
    path = _FONT_CACHE.setdefault(kind, _font_path(kind))
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# category id -> (bottom-left label, accent RGB)
CATEGORY_STYLE = {
    "ninja":        ("BSAI·火影忍术", (255, 107, 53)),
    "strikes":      ("BSAI·徒手拳腿", (224, 178, 74)),
    "grapple":      ("BSAI·摔投缠斗", (126, 150, 196)),
    "weapon":       ("BSAI·兵器剑术", (91, 192, 255)),
    "spell":        ("BSAI·法术斗法", (158, 118, 255)),
    "battlefield": ("BSAI·群战战场", (222, 146, 66)),
    "fight_camera": ("BSAI·打斗运镜", (80, 200, 178)),
    "fx_hit":       ("BSAI·命中破坏", (255, 96, 96)),
}


def find_logo():
    candidates = [
        os.path.join(ROOT, "..", "..", "..", "web", "百声AI-logo-圆形.png"),
        os.path.join(ROOT, "BSAI-LLM-Strata", "web", "bsai-logo.png"),
        os.path.join(os.path.dirname(ROOT), "BSAI-LLM-Strata", "web", "bsai-logo.png"),
    ]
    for c in candidates:
        c = os.path.normpath(c)
        if os.path.exists(c):
            return c
    return None


def parse_templates(js_text):
    """Walk the JS in source order, pairing each template with its category."""
    cat_re = re.compile(r'id:\s*"(\w+)",\s*\n\s*name:\s*"([^"]+)",\s*\n\s*name_en:\s*"([^"]+)"')
    tpl_re = re.compile(
        r'id:\s*"([a-z_]+)",\s*\n\s*name:\s*"([^"]+)",\s*\n\s*cn:\s*"([^"]+)",\s*\n\s*tag:\s*"([^"]+)"'
    )
    events = []
    for m in cat_re.finditer(js_text):
        events.append((m.start(), "cat", m.group(1), m.group(2), m.group(3)))
    for m in tpl_re.finditer(js_text):
        events.append((m.start(), "tpl", m.group(1), m.group(2), m.group(3), m.group(4)))
    events.sort(key=lambda e: e[0])

    current_cat = None
    templates = []
    for ev in events:
        if ev[1] == "cat":
            current_cat = ev[2]
        else:
            _, _, tid, en, cn, tag = ev
            templates.append({"cat": current_cat, "id": tid, "en": en, "cn": cn, "tag": tag})
    return templates


def vgradient(size, top, bot):
    img = Image.new("RGB", (1, size), top)
    px = img.load()
    for y in range(size):
        t = y / (size - 1)
        px[0, y] = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
    return img.resize((size, size))


def center_text(draw, cx, y, text, fnt, fill):
    bb = draw.textbbox((0, 0), text, font=fnt)
    w = bb[2] - bb[0]
    draw.text((cx - w / 2 - bb[0], y), text, font=fnt, fill=fill)
    return bb[3] - bb[1]


def fit_font(draw, text, max_w, start_size, kind):
    size = start_size
    while size > 20:
        f = font(kind, size)
        bb = draw.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] <= max_w:
            return f
        size -= 2
    return font(kind, 20)


def render(tpl, no, logo, label, accent):
    img = vgradient(SIZE, NAVY_TOP, NAVY_BOT)
    d = ImageDraw.Draw(img, "RGBA")

    glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((96, 120, 416, 360), fill=accent + (34,))
    glow = glow.filter(ImageFilter.GaussianBlur(48))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    step = 64
    for x in range(step, SIZE, step):
        d.line([(x, 16), (x, SIZE - 16)], fill=(255, 255, 255, 14), width=1)
    for y in range(step, SIZE, step):
        d.line([(16, y), (SIZE - 16, y)], fill=(255, 255, 255, 14), width=1)

    d.rectangle([16, 16, SIZE - 16, SIZE - 16], outline=GOLD + (255,), width=2)
    d.text((40, 34), no, font=font("bold", 30), fill=GOLD)

    f_cn = fit_font(d, tpl["cn"], 420, 54, "bold")
    f_en = fit_font(d, tpl["en"], 420, 24, "reg")
    f_tag = font("reg", 22)
    center_text(d, SIZE / 2, 196, tpl["cn"], f_cn, WHITE)
    center_text(d, SIZE / 2, 282, tpl["en"], f_en, SUB)
    center_text(d, SIZE / 2, 330, tpl["tag"], f_tag, accent)

    d.text((36, 466), label, font=font("bold", 22), fill=GOLD)

    if logo:
        lg = Image.open(logo).convert("RGBA")
        ls = 104
        lg = lg.resize((ls, ls), Image.LANCZOS)
        img.paste(lg, (SIZE - 20 - ls, SIZE - 20 - ls), lg)

    out = os.path.join(PREV_DIR, f"fight_{tpl['id']}.png")
    img.save(out, "PNG")
    return out


def inject_preview_fields(js_text, templates):
    """Add preview: "fight_<id>.png" right after each tag line (line-based, safe)."""
    lines = js_text.split("\n")
    present = {t["id"] for t in templates}
    out = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        m = re.search(r'id:\s*"([a-z_]+)",', lines[i])
        if m and m.group(1) in present:
            tid = m.group(1)
            # locate the tag line within this block
            j = i + 1
            while j < len(lines) and "tag:" not in lines[j]:
                out.append(lines[j])
                j += 1
            if j < len(lines) and "tag:" in lines[j]:
                out.append(lines[j])
                already = any('preview: "fight_' in out[k] for k in range(max(0, j - 3), j + 1))
                if not already:
                    indent = re.match(r"\s*", lines[j]).group(0)
                    out.append(f'{indent}preview: "fight_{tid}.png",')
                i = j
        i += 1
    return "\n".join(out)


def main():
    os.makedirs(PREV_DIR, exist_ok=True)
    with open(JS_PATH, encoding="utf-8") as f:
        js_text = f.read()
    templates = parse_templates(js_text)
    logo = find_logo()
    print("logo:", logo if logo else "NOT FOUND", "| templates:", len(templates))

    for i, tpl in enumerate(templates, start=1):
        no = f"NO.{i:03d}"
        label, accent = CATEGORY_STYLE.get(tpl["cat"], ("BSAI·打斗", GOLD))
        out = render(tpl, no, logo, label, accent)
        print("rendered:", os.path.basename(out))

    updated = inject_preview_fields(js_text, templates)
    with open(JS_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    print("preview fields injected into fight_templates.js")


if __name__ == "__main__":
    main()
