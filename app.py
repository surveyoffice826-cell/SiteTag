"""SiteTag - AI construction reporting app (Streamlit + Groq)"""
import base64
import io
import json
import math
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from xml.sax.saxutils import escape

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from streamlit_image_coordinates import streamlit_image_coordinates


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# Groq models change often. Override from Secrets if needed.
def models():
    return {
        "text": secret("GROQ_TEXT_MODEL", "openai/gpt-oss-120b"),
        "vision": secret("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
    }


def groq_client():
    key = secret("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets")
    from groq import Groq
    return Groq(api_key=key, timeout=60)


def now():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(secret("TIMEZONE", "Asia/Karachi")))
    except Exception:
        return datetime.now(timezone(timedelta(hours=5)))


# ------------------------------------------------------------------ 8 RULES
SMALL = {"and", "for", "with", "is", "in", "of", "the", "at", "on"}
UPPER = {"FDT", "PCC", "RCC", "WBM", "UGWT", "OHWT"}
SPELLING = {
    "compac": "Compaction", "compaction": "Compaction", "wlall": "Wall",
    "levlll": "Level", "levl": "Level", "plastr": "Plaster",
    "shutering": "Shuttering", "excavtion": "Excavation",
    "sewrage": "Sewerage", "mainhole": "Manhole", "brickwork": "Brick Work",
    "progres": "Progress",
}
SEC = r"(?:Sector [A-Z]\b|MB#\d{2})"
PTH = r"(?:Road|Street|Driveway|Part|House|Masjid|Plaza|Culvert) \d{2}\b"
SID = r"(?:Left|Right) Side\b"


def normalize(text):
    t = " " + (text or "") + " "
    t = re.sub(r"field density test", "FDT", t, flags=re.I)
    for bad, good in SPELLING.items():
        t = re.sub(rf"\b{bad}\b", good, t, flags=re.I)
    t = re.sub(r"\bR\s*/\s*S\b", "Right Side", t, flags=re.I)
    t = re.sub(r"\bL\s*/\s*S\b", "Left Side", t, flags=re.I)
    t = re.sub(r"\bR\s*-?\s*(\d{1,2})\b", r"Road \1", t, flags=re.I)
    t = re.sub(r"\bMB\s*#?\s*(\d{1,2})\b",
               lambda m: f"MB#{int(m[1]):02d}", t, flags=re.I)
    t = re.sub(r"\bSector\s+([A-Za-z])\b",
               lambda m: f"Sector {m[1].upper()}", t, flags=re.I)
    t = re.sub(r"\b(Road|Street|Driveway|Part|House|Masjid|Plaza|Culvert)\s*#?\s*(\d{1,2})\b",
               lambda m: f"{m[1]} {int(m[2]):02d}", t, flags=re.I)
    t = re.sub(r"(?<!sewerage )\bManholes?\b", "Sewerage Manhole", t, flags=re.I)
    t = re.sub(r"\bPCC\b(?!\s+Work)", "PCC Work", t, flags=re.I)
    t = re.sub(r"(?<!electric )\bPole Foundation\b",
               "Electric Pole Foundation", t, flags=re.I)
    t = re.sub(r"\bBrick Work\b(?!\s+of\b)(?=[\s,.]*(?:(?:is|in|at|and|with|Sector|"
               r"MB#|Road|Street|Driveway|Part|Left Side|Right Side)\b|MB#|$))",
               "Brick Work of Sewerage Manhole", t, flags=re.I)
    t = re.sub(r"\bBrick Work\b(?!\s+of\b)", "Brick Work of", t, flags=re.I)
    t = re.sub(r"[,.]", " ", t)
    return " ".join(t.split())


def clean_loc(value):
    v = (value or "").strip()
    if re.fullmatch(r"[A-Za-z]", v):
        v = "Sector " + v.upper()
    return normalize(v)


def pull(pattern, s):
    m = re.search(pattern, s, re.I)
    if not m:
        return "", s
    return m.group(0), " ".join((s[:m.start()] + " " + s[m.end():]).split())


def format_caption(text, sector="", path="", side=""):
    work = normalize(text)
    parts = re.split(r"\s+at\s+(?=(?:Sector|MB#))", work, maxsplit=1, flags=re.I)
    work = parts[0]
    if len(parts) > 1:
        location = parts[1]
    else:
        t_sec, work = pull(SEC, work)
        t_pth, work = pull(PTH, work)
        t_sid, work = pull(SID, work)
        work = re.sub(r"\s+at$", "", work, flags=re.I)
        location = " ".join(x for x in (t_sec or clean_loc(sector),
                                        t_pth or clean_loc(path),
                                        t_sid or clean_loc(side)) if x)
    if not work:
        return ""
    work = re.sub(r"(?<!is )\bin progress\b", "is in Progress", work, flags=re.I)
    if not re.search(r"\b(is|are|was|has been)\b|\b(completed|started)\b", work, re.I):
        work += " is in Progress"
    out = work + (f" at {location}" if location else "")
    if re.search(r"\bSector C\b", out, re.I):
        out = " ".join(re.sub(r"\bCommercial Area\b", "", out, flags=re.I).split())

    words = []
    for i, w in enumerate(out.split()):
        if w.upper() in UPPER or w.upper().startswith("MB#"):
            words.append(w.upper())
        elif w.lower() in SMALL and i:
            words.append(w.lower())
        else:
            words.append(w[:1].upper() + w[1:].lower())
    return " ".join(words)


# ------------------------------- RAG: BM25 + TF-IDF, Reciprocal Rank Fusion
KB = [
    "Sub-grade Compaction is in Progress at Sector A Road 08 Left Side",
    "Sub-base Laying is in Progress at Sector B Road 06 Right Side",
    "WBM Work is in Progress at Sector E Road 02 Part 01",
    "Asphalt Work is in Progress at Sector A Road 01",
    "Kerb Stone Fixing is in Progress at Sector B Street 03 Left Side",
    "Paver Laying is in Progress at Sector C Driveway 01",
    "Box Culvert Steel Fixing is in Progress at Sector E Road 04",
    "Stone Masonry of Retaining Wall is in Progress at Sector A Part 02",
    "Brick Work of Sewerage Manhole is in Progress at Sector B Street 01",
    "Storm Drain Excavation is in Progress at Sector C Road 05",
    "Water Supply Pipe Laying is in Progress at Sector A Street 07",
    "FDT is in Progress at Sector E Road 03 Right Side",
    "Electric Pole Foundation is in Progress at Sector B Road 09",
    "PCC Work of Boundary Wall is in Progress at Sector A",
    "Shuttering of Columns is in Progress at MB#01",
    "Steel Fixing of Slab is in Progress at MB#01",
    "Plaster of Parapet Wall is in Progress at Sector C",
    "Roof Waterproofing is in Progress at MB#01",
    "Grouting of OHWT is in Progress at Sector E",
    "Flooring of Masjid Hall is in Progress at Sector A",
]


@st.cache_resource
def rag_index():
    bm25 = BM25Okapi([d.lower().split() for d in KB])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return bm25, vec, vec.fit_transform(KB)


def retrieve(query, k=5):
    bm25, vec, matrix = rag_index()
    a = bm25.get_scores(query.lower().split())
    b = (matrix @ vec.transform([query]).T).toarray().ravel()
    fused = [0.0] * len(KB)
    for scores in (a, b):
        order = sorted(range(len(KB)), key=lambda i: -scores[i])
        for rank, i in enumerate(order):
            fused[i] += 1 / (60 + rank + 1)
    top = sorted(range(len(KB)), key=lambda i: -fused[i])[:k]
    return [KB[i] for i in top]


def ai_fix(text):
    examples = "\n".join(retrieve(text))
    r = groq_client().chat.completions.create(
        model=models()["text"], temperature=0.1,
        max_completion_tokens=500, extra_body={"reasoning_effort": "low"},
        messages=[
            {"role": "system", "content":
             "Rewrite a civil site note (may be Roman Urdu or misspelled) as ONE short "
             "English work description. Do not invent work, quantities or location. "
             "Do not add a location that is not in the note. Return only the line.\n"
             "Style examples:\n" + examples},
            {"role": "user", "content": text},
        ])
    return (r.choices[0].message.content or text).strip()


def ai_labels(img):
    small = img.copy()
    small.thumbnail((1024, 1024))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=80)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    r = groq_client().chat.completions.create(
        model=models()["vision"], temperature=0.1,
        max_completion_tokens=400, extra_body={"reasoning_effort": "none"},
        messages=[{"role": "user", "content": [
            {"type": "text", "text":
             "Identify up to 4 of the most important clearly visible civil construction "
             "elements. Return only a JSON array: "
             '[{"tag":"Brick Work","x":40,"y":55}] where x and y are the element centre '
             "as percent of image width and height. Tags: max 3 words, no duplicates."},
            {"type": "image_url", "image_url": {"url": url}},
        ]}])
    raw = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        raise ValueError("AI did not return any labels. Please try again.")
    out = []
    for d in json.loads(m[0])[:4]:
        lab = new_label(str(d["tag"]).strip()[:30], d.get("x", 50), d.get("y", 50))
        lab["ai"] = True
        out.append(lab)
    return out


# ------------------------------------------------------------ PHOTO LABELS
SPOTS = [(30, 40), (68, 55), (42, 72), (75, 30)]


def new_label(tag="New Label", x=50, y=50):
    clamp = lambda v: max(0, min(100, int(float(v))))
    st.session_state.uid += 1
    return {"id": st.session_state.uid, "tag": tag, "x": clamp(x), "y": clamp(y)}


def get_font(size, bold=True):
    names = (("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf") if bold
             else ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"))
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def bar_h(w):
    return int(max(36, w * 0.075))


def draw_labels(img, labels, selected=None, reserve=0):
    """Clean layout: tags sit in two columns on the photo edges, never overlapping.
    Returns (image, hits) where hits are positions as fractions of the image."""
    base = img.convert("RGBA")
    w, h = base.size
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    size = max(13, w // 36)
    font = get_font(size)
    pad, margin = size // 2, max(6, w // 60)
    box_h, gap, lw = int(size * 1.7), max(4, size // 3), max(2, size // 9)

    items = []
    for lab in labels:
        tag = lab["tag"].strip()
        if tag:
            items.append({"lab": lab, "tag": tag, "w": d.textlength(tag, font=font) + 2 * pad,
                          "px": lab["x"] * w / 100, "py": lab["y"] * h / 100,
                          "side": "L" if lab["x"] < 50 else "R"})
    top_lim, bot_lim = margin, h - margin - reserve
    for i in items:
        i["x"] = margin if i["side"] == "L" else w - margin - i["w"]
        dx = i["px"] - (i["x"] + i["w"]) if i["side"] == "L" else i["x"] - i["px"]
        i["want"] = i["py"] - box_h / 2
        if dx < 2.2 * size:  # point sits next to its tag: move tag up/down so the arrow shows
            i["want"] += (-2 if i["py"] > (top_lim + bot_lim) / 2 else 2) * box_h
    for side in ("L", "R"):
        grp = sorted((i for i in items if i["side"] == side), key=lambda i: i["want"])
        ys = []
        for i in grp:
            y = max(top_lim, i["want"])
            if ys:
                y = max(y, ys[-1] + box_h + gap)
            ys.append(y)
        limit = bot_lim - box_h
        for k in range(len(ys) - 1, -1, -1):
            ys[k] = min(ys[k], limit)
            limit = ys[k] - box_h - gap
        for i, y in zip(grp, ys):
            i["y"] = max(top_lim, y)
            i["x"] = margin if side == "L" else w - margin - i["w"]

    navy, amber = (15, 23, 42), (245, 158, 11)
    for i in items:
        sel = i["lab"]["id"] == selected
        ax = i["x"] + (i["w"] if i["side"] == "L" else 0)
        ay = i["y"] + box_h / 2
        ang = math.atan2(i["py"] - ay, i["px"] - ax)
        a = size * 0.9
        bx, by = i["px"] - a * 0.8 * math.cos(ang), i["py"] - a * 0.8 * math.sin(ang)
        width = lw + (1 if sel else 0)
        d.line((ax, ay, bx, by), fill=navy + (200,), width=width + 2)
        d.line((ax, ay, bx, by), fill=amber + (255,), width=width)
        tip = [(i["px"], i["py"]),
               (i["px"] - a * math.cos(ang - 0.42), i["py"] - a * math.sin(ang - 0.42)),
               (i["px"] - a * math.cos(ang + 0.42), i["py"] - a * math.sin(ang + 0.42))]
        d.polygon(tip, fill=amber + (255,), outline=navy + (255,))
    hits = []
    for i in items:
        sel = i["lab"]["id"] == selected
        x0, y0, x1, y1 = i["x"], i["y"], i["x"] + i["w"], i["y"] + box_h
        d.rounded_rectangle((x0, y0, x1, y1), radius=box_h // 2,
                            fill=(amber + (250,)) if sel else (navy + (222,)),
                            outline=(255, 255, 255, 170), width=max(1, lw // 2))
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), i["tag"], font=font, anchor="mm",
               fill=navy + (255,) if sel else (255, 255, 255, 255))
        hits.append({"id": i["lab"]["id"], "rect": (x0 / w, y0 / h, x1 / w, y1 / h),
                     "pt": (i["px"] / w, i["py"] / h)})
    return Image.alpha_composite(base, ov).convert("RGB"), hits


def hit_test(hits, cx, cy, aspect):
    best = None
    for hh in hits:
        x0, y0, x1, y1 = hh["rect"]
        if x0 - 0.01 <= cx <= x1 + 0.01 and y0 - 0.01 <= cy <= y1 + 0.01:
            dist = 0
        else:
            dist = math.hypot(cx - hh["pt"][0], (cy - hh["pt"][1]) / aspect)
            if dist > 0.06:
                continue
        if best is None or dist < best[0]:
            best = (dist, hh["id"])
    return best[1] if best else None


def fit(d, text, font, maxw):
    if d.textlength(text, font=font) <= maxw:
        return text
    while text and d.textlength(text + "...", font=font) > maxw:
        text = text[:-1]
    return text.rstrip() + "..."


def stamp_profile(img, p):
    """Add a compact author and date strip to the exported site photo."""
    base = img.convert("RGBA")
    w, h = base.size
    bh = bar_h(w)
    top = h - bh
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle((0, top, w, h), fill=(15, 23, 42, 228))
    d.rectangle((0, top, w, top + max(2, bh // 18)), fill=(245, 158, 11, 255))
    s = max(10, int(bh * 0.30))
    fb, fr = get_font(s), get_font(int(s * 0.9), bold=False)
    x = int(bh * 0.28)
    if p.get("photo"):
        try:
            avatar = Image.open(io.BytesIO(p["photo"])).convert("RGBA")
            side = int(bh * 0.78)
            avatar = ImageOps.fit(avatar, (side, side))
            mask = Image.new("L", (side, side), 0)
            ImageDraw.Draw(mask).ellipse((0, 0, side - 1, side - 1), fill=255)
            ov.paste(avatar, (x, top + (bh - side) // 2), mask)
            x += side + int(s * 0.7)
        except Exception:
            pass
    when = now().strftime("%d-%m-%Y  %H:%M")
    tw = d.textlength(when, font=fr)
    maxw = max(20, w - x - tw - int(bh * 0.6))
    who = " | ".join(v for v in (p["name"].strip(), p["desig"].strip()) if v)
    if who:
        d.text((x, top + bh / 2), fit(d, who, fb, maxw), font=fb,
               fill=(255, 255, 255, 255), anchor="lm")
    d.text((w - int(bh * 0.28), top + bh / 2), when, font=fr,
           fill=(253, 230, 138, 255), anchor="rm")
    return Image.alpha_composite(base, ov).convert("RGB")


def render(img, labels, selected, prof):
    on = prof["stamp"]
    out, hits = draw_labels(img, labels, selected, bar_h(img.width) if on else 0)
    return (stamp_profile(out, prof) if on else out), hits


def to_jpg(img, quality=92, max_side=None):
    if max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# --------------------------------------------------------------------- PDF
def make_pdf(reports, prof):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph,
                                    SimpleDocTemplate, Spacer)
    navy = colors.HexColor("#0F172A")
    title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, leading=22,
                           alignment=1, textColor=navy)
    sub = ParagraphStyle("u", fontName="Helvetica", fontSize=10, leading=14,
                         alignment=1, textColor=colors.HexColor("#475569"))
    sec = ParagraphStyle("s", fontName="Helvetica-Bold", fontSize=13, leading=20,
                         textColor=colors.white, backColor=navy, borderPadding=4,
                         spaceBefore=12, spaceAfter=12)
    cap = ParagraphStyle("c", fontName="Helvetica-Bold", fontSize=10, leading=14,
                         alignment=1, spaceBefore=5, spaceAfter=14)
    story = []
    if prof.get("photo"):
        try:
            iw, ih = Image.open(io.BytesIO(prof["photo"])).size
            scale = min(18 * mm / iw, 18 * mm / ih)
            story += [RLImage(io.BytesIO(prof["photo"]), iw * scale, ih * scale), Spacer(1, 3 * mm)]
        except Exception:
            pass
    story.append(Paragraph("SiteTag Daily Progress Report", title))
    story.append(Paragraph(f"Report Date: {now():%d-%m-%Y}", sub))
    who = " | ".join(v for v in (prof["name"].strip(), prof["desig"].strip()) if v)
    if who:
        story.append(Paragraph("Prepared by: " + escape(who), sub))
    for module in ("Infrastructure", "Structure"):
        items = [r for r in reports if r["module"] == module]
        if not items:
            continue
        story.append(Paragraph(module, sec))
        for r in items:
            iw, ih = Image.open(io.BytesIO(r["image"])).size
            s = min(170 * mm / iw, 100 * mm / ih)
            story.append(KeepTogether([
                RLImage(io.BytesIO(r["image"]), iw * s, ih * s),
                Paragraph(escape(r["caption"]), cap), Spacer(1, 3 * mm)]))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, topMargin=15 * mm, bottomMargin=15 * mm).build(story)
    return buf.getvalue()


# ---------------------------------------------------------- LOGO AND ICONS
NAVY, AMBER = "#0F172A", "#F59E0B"
TAG_PATH = ("M3 4.5A1.5 1.5 0 0 1 4.5 3h6.2a1.5 1.5 0 0 1 1.06.44l8.3 8.3a1.5 1.5 0 0 1 0 2.12"
            "l-6.2 6.2a1.5 1.5 0 0 1-2.12 0l-8.3-8.3A1.5 1.5 0 0 1 3 10.7z")


def _gear_path():
    pts = []
    for k in range(8):
        base = k * math.pi / 4
        for off, r in ((-0.30, 7.4), (-0.17, 9.4), (0.17, 9.4), (0.30, 7.4)):
            a = base + off
            pts.append(f"{12 + r * math.cos(a):.2f} {12 + r * math.sin(a):.2f}")
    return "M" + "L".join(pts) + "z"


# name: (main strokes in navy, accent strokes in amber)
ICONS = {
    "location": ('<path d="M12 21.2s-6.6-5.6-6.6-11.2a6.6 6.6 0 0 1 13.2 0c0 5.6-6.6 11.2-6.6 11.2z"/>',
                 '<circle cx="12" cy="10" r="2.5"/>'),
    "camera": ('<path d="M4 8h3l1.5-2.2h7L17 8h3a1 1 0 0 1 1 1v9.2a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/>',
               '<circle cx="12" cy="13.3" r="3.4"/>'),
    "ai": ('<path d="M10 4.5l1.7 4.6 4.6 1.7-4.6 1.7-1.7 4.6-1.7-4.6-4.6-1.7 4.6-1.7z"/>',
           '<path d="M18.2 14.2l.9 2.4 2.4.9-2.4.9-.9 2.4-.9-2.4-2.4-.9 2.4-.9z"/>'
           '<path d="M18 3v3.4M16.3 4.7h3.4"/>'),
    "tag": ('<path d="' + TAG_PATH + '"/>',
            '<circle cx="7.6" cy="7.6" r="1.3"/><path d="M18.5 17v4.4M16.3 19.2h4.4"/>'),
    "fix": ('<path d="M14 6.2l3.8 3.8-9.2 9.2a1.4 1.4 0 0 1-2 0l-1.8-1.8a1.4 1.4 0 0 1 0-2z"/>',
            '<path d="M18.5 3v3.2M16.9 4.6h3.2M7.2 3.8V6M6.1 4.9h2.2M19.6 14.4v2.4M18.4 15.6h2.4"/>'),
    "description": ('<path d="M6.5 5.5h11a1.5 1.5 0 0 1 1.5 1.5v12.5a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 5 19.5V7a1.5 1.5 0 0 1 1.5-1.5z"/>'
                    '<path d="M9 3.5h6v4H9z"/>',
                    '<path d="M8.6 12.2h6.8M8.6 15.8h4.4"/>'),
    "photo": ('<path d="M4 4.5h16a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-13a1 1 0 0 1 1-1z"/>'
              '<path d="M3.3 17.6l5-4.3 3.6 3 3-2.5 5.8 4.3"/>',
              '<path d="M12 6.8v5M9.8 9.8l2.2 2.2 2.2-2.2"/>'),
    "pdf": ('<path d="M7 3h7l5 5v11.5a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 19.5v-15A1.5 1.5 0 0 1 7.5 3z"/>'
            '<path d="M14 3v5h5"/>',
            '<path d="M12.2 18v-5.600M9.9 14.600l2.3-2.3 2.3 2.3"/>'),
    "share": ('<path d="M13 4.500H6.500A2.5 2.5 0 0 0 4 7v10.500A2.5 2.5 0 0 0 6.5 20h10.500a2.5 2.5 0 0 0 2.5-2.500V12"/>',
              '<path d="M10.5 13.500L20 4M15 4h5v5"/>'),
    "whatsapp": ('<path d="M3.6 20.400l1.3-4.300A8.6 8.6 0 1 1 8 19.300z"/>',
                 '<path d="M9.3 8.900c0 3 2.8 5.8 5.8 5.800l1.2-1.3-2.1-1.1-.9.700c-1-.4-1.8-1.2-2.2-2.200l.7-.9-1.1-2.100z"/>'),
    "report": ('<path d="M12 2.800l2.1 1.5 2.6-.1.9 2.4 2.1 1.5-.8 2.5.8 2.5-2.1 1.5-.9 2.4-2.6-.1L12 20.900l-2.1-1.5-2.6.1-.9-2.4-2.1-1.5.8-2.5-.8-2.5 2.1-1.5.9-2.4 2.6.1z"/>',
               '<path d="M8.6 12.100l2.4 2.4 4.5-4.8"/>'),
    "settings": ('<path d="' + _gear_path() + '"/>', '<circle cx="12" cy="12" r="3"/>'),
}


def icon_svg(name, main=NAVY, accent=AMBER, size=24, sw=2):
    m, a = ICONS[name]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" '
            f'height="{size}" fill="none" stroke-linecap="round" stroke-linejoin="round" '
            f'stroke-width="{sw}"><g stroke="{main}">{m}</g><g stroke="{accent}">{a}</g></svg>')


def uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def icon_uri(name, main=NAVY, accent=AMBER):
    return uri(icon_svg(name, main, accent))


def logo_svg(size=64):
    grid = "".join(f"M{x} 3V21" for x in (7, 10, 13, 16, 19)) + "".join(
        f"M3 {y}H21" for y in (7, 10, 13, 16, 19))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="{size}" height="{size}">'
            f'<defs><clipPath id="t"><path d="{TAG_PATH}"/></clipPath></defs>'
            f'<rect width="64" height="64" rx="16" fill="{NAVY}"/>'
            f'<path d="M11 22v-7a4 4 0 0 1 4-4h7M42 11h7a4 4 0 0 1 4 4v7M53 42v7a4 4 0 0 1-4 4h-7'
            f'M22 53h-7a4 4 0 0 1-4-4v-7" fill="none" stroke="{AMBER}" stroke-width="3.2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            f'<g transform="translate(14 14) scale(1.5)" fill="none" stroke-linecap="round" stroke-linejoin="round">'
            f'<g clip-path="url(#t)"><path d="{grid}" stroke="{AMBER}" stroke-width=".55" opacity=".85"/></g>'
            f'<path d="{TAG_PATH}" stroke="{AMBER}" stroke-width="1.75"/>'
            f'<circle cx="7.6" cy="7.6" r="1.35" stroke="{AMBER}" stroke-width="1.4"/></g></svg>')


def icon_css():
    """CSS that puts the icons inside buttons (by widget key) and before headings."""
    mono = lambda n, c=NAVY: icon_uri(n, c, c)
    spec = (("b_ai", "ai", mono("ai")), ("b_tag", "tag", icon_uri("tag")),
            ("b_fix", "fix", icon_uri("fix")), ("b_photo", "photo", icon_uri("photo")),
            ("b_pdf", "pdf", icon_uri("pdf")), ("b_report", "report", mono("report")),
            ("b_daypdf", "pdf", mono("pdf")), ("wa", "whatsapp", mono("whatsapp", "#FFFFFF")))
    out = []
    for key, _, u in spec:
        out.append(f'.st-key-{key} button p::before,.st-key-{key} a p::before{{content:"";'
                   f'display:inline-block;width:20px;height:20px;margin-right:8px;vertical-align:-4px;'
                   f'background:url("{u}") center/contain no-repeat}}')
    for name in ICONS:
        out.append(f'.ic-{name}::before{{content:"";display:inline-block;width:18px;height:18px;'
                   f'margin-right:7px;vertical-align:-4px;'
                   f'background:url("{icon_uri(name)}") center/contain no-repeat}}')
    return "\n".join(out)


LOGO_PNG = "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"


# ------------------------------------------------------------------- SHARE
SHARE_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif}
button{display:flex;align-items:center;justify-content:center;gap:9px;
width:100%;height:50px;border:0;border-radius:16px;background:__BG__;color:__FG__;
font-size:16px;font-weight:600;box-shadow:0 6px 16px rgba(15,23,42,.14);cursor:pointer}
button:active{transform:scale(.98)}#m{font-size:12px;color:#475569;margin-top:6px;text-align:center}
</style></head><body><button id="b">__ICON__<span>__LABEL__</span></button><div id="m"></div><script>
const B64="__B64__",NAME=__NAME__,MIME=__MIME__,TEXT=__TEXT__;
const btn=document.getElementById('b'),msg=document.getElementById('m');
function mk(){const s=atob(B64),a=new Uint8Array(s.length);
for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new File([a],NAME,{type:MIME});}
function save(f){const u=URL.createObjectURL(f),a=document.createElement('a');
a.href=u;a.download=NAME;a.click();}
btn.onclick=async()=>{msg.textContent='';const f=mk(),d={files:[f],title:NAME,text:TEXT};
try{
 if(navigator.canShare&&navigator.canShare(d)){await navigator.share(d);msg.textContent='Shared successfully';}
 else if(navigator.share){await navigator.share({title:NAME,text:TEXT});
  msg.textContent='Only the caption can be shared in this browser. Save the photo to attach it manually.';}
 else{save(f);msg.textContent='Sharing is not supported in this browser. The file has been downloaded.';}
}catch(e){
 if(e&&e.name==='AbortError')return;
 if(e&&(e.name==='NotAllowedError'||e.name==='SecurityError')){save(f);
  msg.textContent='Sharing permission was denied. The file has been downloaded.';}
 else msg.textContent='Unable to share: '+(e&&e.message?e.message:e);}};
</script></body></html>"""


def share_html(label, filename, mime, data, text="", bg="#F59E0B", fg="#0F172A", icon="share"):
    def js(v):
        return json.dumps(v).replace("</", "<\\/")
    return (SHARE_HTML.replace("__ICON__", icon_svg(icon, NAVY, NAVY, 22) if icon else "")
            .replace("__LABEL__", escape(label)).replace("__BG__", bg)
            .replace("__FG__", fg).replace("__B64__", base64.b64encode(data).decode())
            .replace("__NAME__", js(filename)).replace("__MIME__", js(mime))
            .replace("__TEXT__", js(text)))


def share_button(*a, **k):
    components.html(share_html(*a, **k), height=82)


# ---------------------------------------------------------------------- UI
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--navy:#0F172A;--amber:#F59E0B;--green:#10B981;--sub:#64748B}
.stApp,.stApp p,.stApp label,.stApp button,.stApp input,.stApp textarea,.stApp h1,.stApp h2,
.stApp h3,.stApp div[data-baseweb]{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",
"SF Pro Display","Inter",system-ui,sans-serif!important}
.stApp{color:var(--navy);background:
 radial-gradient(900px 520px at 0% -8%,#FDE7BE 0%,transparent 62%),
 radial-gradient(800px 480px at 100% 0%,#D7E5FF 0%,transparent 58%),#F5F7FB}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:560px;padding:3.4rem 1rem 4rem}
.hero{display:flex;align-items:center;gap:14px;padding:6px 6px 16px}
.hero img{width:58px;height:58px;border-radius:16px;box-shadow:0 10px 24px rgba(15,23,42,.28)}
.hero b{display:block;font-size:36px;letter-spacing:-1.2px;font-weight:700;line-height:1.02}
.hero b i{font-style:normal;color:var(--amber)}
.hero span{display:block;color:var(--sub);font-size:13.5px;margin-top:4px}
.side-h{font-size:22px;font-weight:700;margin:2px 0 12px;letter-spacing:-.3px}
.side-h::before{width:24px!important;height:24px!important;vertical-align:-5px!important}
[data-testid="stSidebar"]{background:rgba(255,255,255,.72);backdrop-filter:blur(26px) saturate(180%);
 -webkit-backdrop-filter:blur(26px) saturate(180%)}
.sec{font-size:12px;letter-spacing:.07em;font-weight:600;color:var(--sub);
 text-transform:uppercase;margin:18px 8px 6px}
div[class*="st-key-card"]{background:rgba(255,255,255,.64);backdrop-filter:blur(26px) saturate(180%);
 -webkit-backdrop-filter:blur(26px) saturate(180%);border:1px solid rgba(255,255,255,.85)!important;
 border-radius:28px!important;box-shadow:0 12px 34px rgba(15,23,42,.08),inset 0 1px 0 #fff;padding:8px 6px}
[data-testid="stWidgetLabel"] p{font-size:13px;font-weight:500;color:var(--sub)}
[role="tablist"]{background:rgba(118,118,128,.16)!important;border-radius:15px;padding:3px;gap:0;
 border:0!important;box-shadow:none!important}
[role="tablist"]::after,[role="tablist"]::before{display:none!important}
[role="tab"]{flex:1;justify-content:center;height:38px;border-radius:12px!important;font-weight:600;
 color:#334155;padding:0 6px;border:0!important;background:transparent}
[role="tab"][aria-selected="true"]{background:#fff;color:var(--navy);box-shadow:0 2px 10px rgba(0,0,0,.12)}
[role="tab"] p{color:inherit}
[role="tab"] > div:not([data-testid]){display:none!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none!important}
[data-testid="stButtonGroup"] button{border-radius:999px!important;border:0!important;min-height:38px;
 background:rgba(118,118,128,.14);color:var(--navy);font-weight:600;box-shadow:none}
[data-testid="stButtonGroup"] button p{color:inherit}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-selected="true"]{background:var(--navy)!important;
 color:#fff!important}
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[data-selected="true"] *{color:#fff!important}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"]{
 background:var(--amber)!important;color:var(--navy)!important;
 box-shadow:0 4px 12px rgba(245,158,11,.35)}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] *,
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] *{
 color:var(--navy)!important}
[role="tab"]::after,[role="tab"]::before,[role="tablist"] + div::before{display:none!important;
 background:transparent!important}
label:has(input[role="switch"])[data-selected="true"] > div:first-of-type{
 background:var(--amber)!important}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button,[data-testid="stBaseButton-pills"],
[data-testid="stBaseButton-pillsActive"]{border-radius:16px;font-weight:600;min-height:46px;
 transition:transform .12s ease}
[data-testid="stBaseButton-primary"]{background:var(--amber);color:var(--navy);border:0;
 box-shadow:0 6px 16px rgba(245,158,11,.35)}
[data-testid="stBaseButton-primary"]:hover{background:#FBB02D;color:var(--navy)}
[data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button{
 background:rgba(255,255,255,.8);color:var(--navy);border:1px solid rgba(15,23,42,.08);
 box-shadow:0 4px 14px rgba(15,23,42,.06)}
[data-testid="stBaseButton-primary"]:active,[data-testid="stBaseButton-secondary"]:active{
 transform:scale(.98)}
[data-testid="stBaseButton-pills"],[data-testid="stBaseButton-pillsActive"]{min-height:38px;
 border-radius:999px;background:rgba(118,118,128,.14);border:0;color:var(--navy)}
[data-testid="stBaseButton-pillsActive"]{background:var(--navy);color:#fff}
[data-testid="stBaseButton-pillsActive"] p{color:#fff}
.st-key-wa a{background:var(--green)!important;color:#fff!important;border:0!important;
 border-radius:16px;min-height:46px;font-weight:600;box-shadow:0 6px 16px rgba(16,185,129,.3)}
[data-testid="stTextInputRootElement"],[data-testid="stTextAreaRootElement"],
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"]{
 background:rgba(118,118,128,.12)!important;border:0!important;border-radius:14px!important;
 box-shadow:none!important}
.stTextInput input,.stTextArea textarea{background:transparent!important;border:0!important;
 color:var(--navy)}
[data-testid="stFileUploaderDropzone"]{background:rgba(118,118,128,.10);border:1px dashed rgba(15,23,42,.18);
 border-radius:18px}
[data-testid="stExpander"]{border:0;background:rgba(118,118,128,.10);border-radius:16px}
[data-testid="stCode"]{border-radius:16px}
div[data-testid="stImageCoordinates"] img,iframe[title*="image_coordinates"]{border-radius:20px}
</style>"""
CSS = CSS.replace("</style>", icon_css() + "\n</style>")


def sec(text, icon):
    st.markdown(f'<div class="sec ic-{icon}">{text}</div>', unsafe_allow_html=True)


def pick(label, key, options, hint, suffix=""):
    """Few quick buttons + a text box: any value can be typed and edited."""
    ss = st.session_state
    ss.setdefault(key, "")

    def from_pill():
        if ss.get(key + "_pill"):
            ss[key] = ss[key + "_pill"] + suffix

    def from_text():
        ss[key + "_pill"] = None

    st.pills(label, options, key=key + "_pill", on_change=from_pill)
    st.text_input(label, key=key, placeholder=hint, on_change=from_text,
                  label_visibility="collapsed")
    return ss[key].strip()


def get_profile():
    ss = st.session_state
    return {"name": ss.p_name, "desig": ss.p_desig,
            "photo": ss.p_photo, "stamp": ss.p_stamp}


def main():
    st.set_page_config(page_title="SiteTag", layout="centered",
                       page_icon=Image.open(io.BytesIO(base64.b64decode(LOGO_PNG))))
    st.markdown(CSS + f'<div class="hero"><img src="{uri(logo_svg(64))}" alt="SiteTag">'
                '<div><b>Site<i>Tag</i></b><span>Civil site reporting, simplified</span></div></div>',
                unsafe_allow_html=True)
    ss = st.session_state
    for k, v in {"uid": 0, "labels": [], "reports": [], "desc": "", "photo_id": None,
                 "widget_n": 0, "selected": None, "last_click": None, "msg": None,
                 "photo_n": 0, "p_photo": None, "p_stamp": True,
                 "p_name": "", "p_desig": "", "include_profile_pdf": True}.items():
        ss.setdefault(k, v)
    if "flash" in ss:
        st.success(ss.pop("flash"))

    # Settings live in the side panel; profile is the first section.
    with st.sidebar:
        st.markdown('<div class="side-h ic-settings">Settings</div>', unsafe_allow_html=True)
        with st.expander("Profile", expanded=True):
            st.caption("Add your profile photo first, then enter your details.")
            avatar_file = st.file_uploader("Profile photo", type=["jpg", "jpeg", "png", "webp"],
                                           key=f"profile_photo_{ss.photo_n}")
            if avatar_file:
                try:
                    avatar = ImageOps.fit(Image.open(avatar_file).convert("RGB"), (600, 600))
                    buf = io.BytesIO()
                    avatar.save(buf, format="JPEG", quality=90)
                    ss.p_photo = buf.getvalue()
                except Exception as e:
                    st.error(f"Unable to load profile photo: {e}")
            if ss.p_photo:
                st.image(ss.p_photo, width=112)
                if st.button("Remove profile photo", use_container_width=True):
                    ss.p_photo = None
                    ss.photo_n += 1
                    st.rerun()
            st.text_input("Full name", key="p_name", placeholder="")
            st.text_input("Designation", key="p_desig", placeholder="")
            if st.button("Save profile", type="primary", use_container_width=True):
                st.session_state["profile_saved_notice"] = True
                st.rerun()
            st.caption("Profile details are held for the current session. Persistent saving across refreshes requires browser storage or a database.")
            if ss.pop("profile_saved_notice", False):
                st.success("Profile saved for this session")
        with st.expander("Report preferences"):
            st.toggle("Add profile and date to pictures", key="p_stamp")
            st.toggle("Include profile photo in PDF", key="include_profile_pdf")
        with st.expander("Data and storage"):
            st.caption("Saved reports are currently kept in this browser session.")
            if st.button("Clear all saved reports", use_container_width=True):
                ss.reports = []
                st.success("Saved reports cleared")
        with st.expander("About SiteTag"):
            st.caption("SiteTag helps civil engineering teams create clear, consistent site progress reports.")
            st.caption("Version 1.0")

    tab_new, tab_rep = st.tabs(["Report", f"Saved ({len(ss.reports)})"])

    # ------------------------------------------------------------ NEW REPORT
    with tab_new:
        module = st.segmented_control("Module", ["Infrastructure", "Structure"],
                                      default="Infrastructure", key="module",
                                      label_visibility="collapsed") or "Infrastructure"

        sec("Location", "location")
        with st.container(border=True, key="card_loc"):
            sector = pick("Sector / Block", "sector",
                          ["Sector A", "Sector B", "Sector C", "MB01"],
                          "Enter a sector or block")
            if module == "Infrastructure":
                path = pick("Path / Unit", "path_i", ["Road", "Street", "Driveway", "Part"],
                            "Enter a road or path", suffix=" ")
                side = pick("Side", "side_i", ["Left Side", "Right Side"],
                            "Enter a side")
            else:
                path = pick("Building / Unit", "path_s", ["Masjid", "House", "Plaza", "Part"],
                            "Enter a building or unit", suffix=" ")
                side = pick("Floor", "side_s",
                            ["Ground Floor", "First Floor", "Second Floor", "Roof"],
                            "Enter a floor level")

        sec("Photo", "camera")
        prof = get_profile()
        with st.container(border=True, key="card_photo"):
            source = st.segmented_control("Source", ["Gallery", "Camera"], default="Gallery",
                                          key="source", label_visibility="collapsed") or "Gallery"
            key = f"{source}_{ss.widget_n}"
            file = (st.camera_input("Photo", key=key) if source == "Camera" else
                    st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], key=key))

            if file:
                if ss.photo_id != file.file_id:
                    ss.photo_id, ss.labels, ss.selected = file.file_id, [], None
                    ss.last_click, ss.lab_pick, ss.desc = None, None, ""
                img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                img.thumbnail((2400, 2400))
                pv = img.copy()
                pv.thumbnail((1000, 1000))

                c1, c2 = st.columns(2)
                if c1.button("AI Auto-Label", key="b_ai", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Analyzing photo..."):
                            fresh = ai_labels(img)
                        ss.labels = [l for l in ss.labels if not l.get("ai")] + fresh
                        ss.selected, ss.lab_pick = None, None
                    except Exception as e:
                        st.error(f"AI labeling failed. You can add labels manually. ({e})")
                if c2.button("Add Label", key="b_tag", use_container_width=True):
                    ss.labels.append(new_label("New Label", *SPOTS[len(ss.labels) % 4]))

                shown, hits = render(pv, ss.labels, ss.selected, prof)
                click = streamlit_image_coordinates(
                    shown, key=f"img_{ss.widget_n}", width="stretch",
                    image_format="JPEG", jpeg_quality=88)
                if ss.labels:
                    st.caption("Select a label on the photo to generate its description")
                if click:
                    stamp = (click["x"], click["y"], click.get("unix_time"))
                    if stamp != ss.last_click:
                        ss.last_click = stamp
                        hit = hit_test(hits, click["x"] / click["width"],
                                       click["y"] / click["height"], pv.width / pv.height)
                        if hit is not None:
                            ss.selected, ss.lab_pick = hit, hit
                            ss.desc = format_caption(
                                next(l["tag"] for l in ss.labels if l["id"] == hit))
                            st.rerun()

                if ss.labels:
                    tags = {l["id"]: l["tag"] for l in ss.labels}

                    def choose():
                        sid = ss.get("lab_pick")
                        if sid in tags:
                            ss.selected = sid
                            ss.desc = format_caption(tags[sid])
                    st.pills("Select a label", list(tags), key="lab_pick",
                             format_func=lambda i: tags[i], on_change=choose)
                    with st.expander("Edit labels"):
                        for lab in list(ss.labels):
                            i = lab["id"]
                            lab["tag"] = st.text_input("Text", lab["tag"], key=f"tag{i}")
                            lab["x"] = st.slider("Arrow left / right", 0, 100, lab["x"], key=f"x{i}")
                            lab["y"] = st.slider("Arrow up / down", 0, 100, lab["y"], key=f"y{i}")
                            if st.button("Delete", key=f"del{i}"):
                                ss.labels.remove(lab)
                                if ss.selected == i:
                                    ss.selected = None
                                ss.lab_pick = None
                                st.rerun()
                            st.divider()

        if file:
            sec("Description", "description")
            with st.container(border=True, key="card_desc"):
                def magic():
                    raw = ss.desc
                    if not raw.strip():
                        ss.msg = ("warning", "Enter a work description first")
                        return
                    ss.msg = None
                    try:
                        raw = ai_fix(raw)
                    except Exception as e:
                        ss.msg = ("info", f"AI formatting was unavailable. Standard formatting rules were applied. ({e})")
                    ss.desc = format_caption(raw)

                st.text_area("Description", key="desc", height=90,
                             placeholder="Enter a work description or select a photo label")
                st.button("Magic Auto-Fix", key="b_fix", on_click=magic, use_container_width=True)
                if ss.msg:
                    getattr(st, ss.msg[0])(ss.msg[1])
                caption = format_caption(ss.desc, sector, path, side)
                if caption:
                    st.markdown("**Official Caption**")
                    st.code(caption, language=None, wrap_lines=True)

            sec("Save and Share", "photo")
            with st.container(border=True, key="card_share"):
                full, _ = render(img, ss.labels, None, prof)
                jpg = to_jpg(full)
                one = {"module": module, "caption": caption or " ", "image": jpg}
                c1, c2 = st.columns(2)
                c1.download_button("Save Picture", jpg, "sitetag.jpg", "image/jpeg", key="b_photo",
                                   use_container_width=True)
                c2.download_button("Save PDF", key="b_pdf", data=make_pdf([one], prof if prof.get("photo") and ss.include_profile_pdf else {**prof, "photo": None}), file_name="sitetag.pdf",
                                   mime="application/pdf", use_container_width=True,
                                   disabled=not caption)
                share_button("Share Picture", "sitetag.jpg",
                             "image/jpeg", to_jpg(full, 88, 1800), caption)
                if caption:
                    with st.container(key="wa"):
                        st.link_button("Share caption on WhatsApp",
                                       "https://wa.me/?text=" + quote(caption),
                                       use_container_width=True)

                def add_report(mod, cap, data):
                    ss.reports.append({"module": mod, "caption": cap, "image": data})
                    ss.labels, ss.selected, ss.photo_id, ss.lab_pick = [], None, None, None
                    ss.last_click, ss.desc = None, ""
                    ss.widget_n += 1
                    ss.flash = "Report saved successfully"

                st.button("Add to Today's Reports", key="b_report", type="primary", use_container_width=True,
                          disabled=not caption, on_click=add_report,
                          args=(module, caption, jpg))

    # --------------------------------------------------------- SAVED REPORTS
    with tab_rep:
        if not ss.reports:
            st.info("No saved reports yet.")
        else:
            st.warning("Download your PDF before leaving or refreshing this session.")
            chosen = []
            for n, r in enumerate(ss.reports):
                with st.container(border=True, key=f"card_rep{n}"):
                    st.image(r["image"], use_container_width=True)
                    if st.checkbox(r["caption"], value=True, key=f"pick{n}"):
                        chosen.append(r)
                    if st.button("Remove", key=f"rm{n}"):
                        ss.reports.pop(n)
                        st.rerun()
            if chosen:
                pdf = make_pdf(chosen, (lambda p: p if p.get("photo") and ss.include_profile_pdf else {**p, "photo": None})(get_profile()))
                name = f"SiteTag_{now():%Y-%m-%d}.pdf"
                st.download_button("Generate Daily PDF Report", pdf, name, "application/pdf", key="b_daypdf",
                                   type="primary", use_container_width=True)
                share_button("Share PDF", name, "application/pdf", pdf)



if __name__ == "__main__":
    main()
