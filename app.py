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


# ------------------------------------------------------------------- SHARE
SHARE_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif}
button{width:100%;height:50px;border:0;border-radius:16px;background:__BG__;color:__FG__;
font-size:16px;font-weight:600;box-shadow:0 6px 16px rgba(15,23,42,.14);cursor:pointer}
button:active{transform:scale(.98)}#m{font-size:12px;color:#475569;margin-top:6px;text-align:center}
</style></head><body><button id="b">__LABEL__</button><div id="m"></div><script>
const B64="__B64__",NAME=__NAME__,MIME=__MIME__,TEXT=__TEXT__;
const btn=document.getElementById('b'),msg=document.getElementById('m');
function mk(){const s=atob(B64),a=new Uint8Array(s.length);
for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new File([a],NAME,{type:MIME});}
function save(f){const u=URL.createObjectURL(f),a=document.createElement('a');
a.href=u;a.download=NAME;a.click();}
btn.onclick=async()=>{msg.textContent='';const f=mk(),d={files:[f],title:NAME,text:TEXT};
try{
 if(navigator.canShare&&navigator.canShare(d)){await navigator.share(d);msg.textContent='Share ho gayi';}
 else if(navigator.share){await navigator.share({title:NAME,text:TEXT});
  msg.textContent='Only the caption can be shared in this browser. Save the photo to attach it manually.';}
 else{save(f);msg.textContent='Sharing is not supported in this browser. The file has been downloaded.';}
}catch(e){
 if(e&&e.name==='AbortError')return;
 if(e&&(e.name==='NotAllowedError'||e.name==='SecurityError')){save(f);
  msg.textContent='Sharing permission was denied. The file has been downloaded.';}
 else msg.textContent='Unable to share: '+(e&&e.message?e.message:e);}};
</script></body></html>"""


def share_html(label, filename, mime, data, text="", bg="#F59E0B", fg="#0F172A"):
    def js(v):
        return json.dumps(v).replace("</", "<\\/")
    return (SHARE_HTML.replace("__LABEL__", escape(label)).replace("__BG__", bg)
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
.block-container{max-width:560px;padding:1rem 1rem 4rem}
.hero{padding:6px 6px 14px}.hero b{font-size:34px;letter-spacing:-.8px;font-weight:700}
.hero span{display:block;color:var(--sub);font-size:14px;margin-top:-2px}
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
    st.set_page_config(page_title="SiteTag", page_icon="🏗️", layout="centered")
    st.markdown(CSS + '<div class="hero"><b>SiteTag</b><span>Construction site reporting, simplified</span></div>',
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
        st.markdown("## Settings")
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

        st.markdown('<div class="sec">1 · Location</div>', unsafe_allow_html=True)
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

        st.markdown('<div class="sec">2 · Photo</div>', unsafe_allow_html=True)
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
                if c1.button("✨ AI Auto-Label", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Analyzing photo..."):
                            fresh = ai_labels(img)
                        ss.labels = [l for l in ss.labels if not l.get("ai")] + fresh
                        ss.selected, ss.lab_pick = None, None
                    except Exception as e:
                        st.error(f"AI labeling failed. You can add labels manually. ({e})")
                if c2.button("➕ Add Label", use_container_width=True):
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
                            lab["x"] = st.slider("Teer left / right", 0, 100, lab["x"], key=f"x{i}")
                            lab["y"] = st.slider("Teer up / down", 0, 100, lab["y"], key=f"y{i}")
                            if st.button("🗑️ Delete", key=f"del{i}"):
                                ss.labels.remove(lab)
                                if ss.selected == i:
                                    ss.selected = None
                                ss.lab_pick = None
                                st.rerun()
                            st.divider()

        if file:
            st.markdown('<div class="sec">3 · Description</div>', unsafe_allow_html=True)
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
                st.button("🪄 Magic Auto-Fix", on_click=magic, use_container_width=True)
                if ss.msg:
                    getattr(st, ss.msg[0])(ss.msg[1])
                caption = format_caption(ss.desc, sector, path, side)
                if caption:
                    st.markdown("**Official Caption**")
                    st.code(caption, language=None, wrap_lines=True)

            st.markdown('<div class="sec">4 · Save and Share</div>', unsafe_allow_html=True)
            with st.container(border=True, key="card_share"):
                full, _ = render(img, ss.labels, None, prof)
                jpg = to_jpg(full)
                one = {"module": module, "caption": caption or " ", "image": jpg}
                c1, c2 = st.columns(2)
                c1.download_button("🖼️ Save Picture", jpg, "sitetag.jpg", "image/jpeg",
                                   use_container_width=True)
                c2.download_button("📄 Save PDF", make_pdf([one], prof if prof.get("photo") and ss.include_profile_pdf else {**prof, "photo": None}), "sitetag.pdf",
                                   "application/pdf", use_container_width=True,
                                   disabled=not caption)
                share_button("📤 Share Picture (WhatsApp, Telegram, Email...)", "sitetag.jpg",
                             "image/jpeg", to_jpg(full, 88, 1800), caption)
                if caption:
                    with st.container(key="wa"):
                        st.link_button("📲 Share caption on WhatsApp",
                                       "https://wa.me/?text=" + quote(caption),
                                       use_container_width=True)

                def add_report(mod, cap, data):
                    ss.reports.append({"module": mod, "caption": cap, "image": data})
                    ss.labels, ss.selected, ss.photo_id, ss.lab_pick = [], None, None, None
                    ss.last_click, ss.desc = None, ""
                    ss.widget_n += 1
                    ss.flash = "Report saved successfully"

                st.button("✅ Add to Today's Reports", type="primary", use_container_width=True,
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
                    if st.button("🗑️ Remove", key=f"rm{n}"):
                        ss.reports.pop(n)
                        st.rerun()
            if chosen:
                pdf = make_pdf(chosen, (lambda p: p if p.get("photo") and ss.include_profile_pdf else {**p, "photo": None})(get_profile()))
                name = f"SiteTag_{now():%Y-%m-%d}.pdf"
                st.download_button("📄 Generate Daily PDF Report", pdf, name, "application/pdf",
                                   type="primary", use_container_width=True)
                share_button("📤 Share PDF", name, "application/pdf", pdf)



if __name__ == "__main__":
    main()
