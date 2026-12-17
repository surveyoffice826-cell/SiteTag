"""SiteTag - AI construction reporting app (Streamlit + Groq)"""
import base64
import io
import json
import math
import re
from datetime import date
from urllib.parse import quote
from xml.sax.saxutils import escape

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# Groq models change often. Override any of them from Secrets.
def models():
    return {
        "text": secret("GROQ_TEXT_MODEL", "openai/gpt-oss-120b"),
        "vision": secret("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
        "voice": secret("GROQ_VOICE_MODEL", "whisper-large-v3-turbo"),
    }


def groq_client():
    key = secret("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY Secrets mein nahi hai")
    from groq import Groq
    return Groq(api_key=key, timeout=60)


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


def format_caption(text, sector="", path="", number=1, side=""):
    t = " " + (text or "") + " "
    t = re.sub(r"field density test", "FDT", t, flags=re.I)
    for bad, good in SPELLING.items():
        t = re.sub(rf"\b{bad}\b", good, t, flags=re.I)
    t = re.sub(r"\bR\s*/\s*S\b", "Right Side", t, flags=re.I)
    t = re.sub(r"\bL\s*/\s*S\b", "Left Side", t, flags=re.I)
    t = re.sub(r"\bR\s*-?\s*(\d{1,2})\b", r"Road \1", t, flags=re.I)
    t = re.sub(r"\bMB\s*#?\s*(\d{1,2})\b",
               lambda m: f"MB#{int(m[1]):02d}", t, flags=re.I)
    t = re.sub(r"\b(Road|Street|Driveway|Part)\s*#?\s*(\d{1,2})\b",
               lambda m: f"{m[1]} {int(m[2]):02d}", t, flags=re.I)
    t = re.sub(r"(?<!sewerage )\bManholes?\b", "Sewerage Manhole", t, flags=re.I)
    t = re.sub(r"\bPCC\b(?!\s+Work)", "PCC Work", t, flags=re.I)
    t = re.sub(r"(?<!electric )\bPole Foundation\b",
               "Electric Pole Foundation", t, flags=re.I)
    t = re.sub(r"\bBrick Work\b(?!\s+of\b)(?=[\s,.]*(?:(?:is|in|at|and|with|Sector|MB#|Road|Street|Driveway|Part|Left Side|Right Side)\b|MB#|$))",
               "Brick Work of Sewerage Manhole", t, flags=re.I)
    t = re.sub(r"\bBrick Work\b(?!\s+of\b)", "Brick Work of", t, flags=re.I)
    t = re.sub(r"\s*\bCommercial Area\b", "",
               t, flags=re.I) if (sector == "Sector C" or
                                  re.search(r"sector c\b", t, re.I)) else t
    t = re.sub(r"[,.]", " ", t)
    t = " ".join(t.split())

    parts = re.split(r"\s+at\s+(?=(?:Sector|MB#))", t, maxsplit=1, flags=re.I)
    work = parts[0]
    location = parts[1] if len(parts) > 1 else ""
    if not location:
        loc = (r"\b(?:Sector [A-Z]|(?:Road|Street|Driveway|Part) \d{2}|Left Side|Right Side)\b"
               r"|\bMB#\d{2}")
        typed = re.findall(loc, work, flags=re.I)
        work = " ".join(re.sub(loc, " ", work, flags=re.I).split())
        if any(re.match(r"(Sector|MB#)", x, re.I) for x in typed):
            sector = ""
        if any(re.match(r"(Road|Street|Driveway|Part) ", x, re.I) for x in typed):
            path = ""
        if any(re.search(r"Side$", x, re.I) for x in typed):
            side = ""
        bits = []
        if sector:
            bits.append("MB#01" if sector == "MB01" else sector)
        if path:
            bits.append(f"{path} {int(number):02d}")
        if side:
            bits.append(side)
        first = [x for x in typed if re.match(r"(Sector|MB#)", x, re.I)]
        rest = [x for x in typed if x not in first]
        bits = first + bits[:1 if sector else 0] + rest + bits[1 if sector else 0:]
        location = " ".join(bits)
    if not work:
        return ""
    work = re.sub(r"(?<!is )\bin progress\b", "is in Progress", work, flags=re.I)
    status = r"\b(is|are|was|has been)\b|\b(completed|started|in progress)\b"
    if not re.search(status, work, re.I):
        work += " is in Progress"
    out = work + (f" at {location}" if location else "")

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
             "Identify up to 5 clearly visible civil construction elements. Return only "
             'a JSON array: [{"tag":"Brick Work","x":40,"y":55}] where x and y are the '
             "element centre as percent of image width and height. Tags: max 4 words."},
            {"type": "image_url", "image_url": {"url": url}},
        ]}])
    raw = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        raise ValueError("AI ne labels nahi diye, dobara try karein")
    out = []
    for d in json.loads(m[0])[:5]:
        out.append(new_label(str(d["tag"]), d.get("x", 50), d.get("y", 50)))
    return out


def transcribe(audio):
    r = groq_client().audio.transcriptions.create(
        file=("note.wav", audio.getvalue()), model=models()["voice"])
    return r.text


# ------------------------------------------------------------ PHOTO LABELS
def new_label(tag="New Label", x=50, y=50):
    clamp = lambda v: max(0, min(100, int(float(v))))
    st.session_state.uid += 1
    x, y = clamp(x), clamp(y)
    return {"id": st.session_state.uid, "tag": tag, "x": x, "y": y,
            "tx": clamp(x + 15 if x < 60 else x - 15),
            "ty": clamp(y - 18 if y > 25 else y + 18)}


def get_font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_labels(img, labels):
    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    size = max(14, min(w, h) // 32)
    font, lw = get_font(size), max(2, size // 7)
    for lab in labels:
        if not lab["tag"].strip():
            continue
        px, py = lab["x"] * w / 100, lab["y"] * h / 100
        tx, ty = lab["tx"] * w / 100, lab["ty"] * h / 100
        box = d.textbbox((0, 0), lab["tag"], font=font)
        bw, bh, pad = box[2] - box[0], box[3] - box[1], size // 2
        left = min(max(tx - bw / 2, pad), max(pad, w - bw - pad))
        top = min(max(ty - bh / 2, pad), max(pad, h - bh - pad))
        cx, cy = left + bw / 2, top + bh / 2
        d.line((cx, cy, px, py), fill="#F59E0B", width=lw)
        ang, a = math.atan2(py - cy, px - cx), size * 0.8
        d.polygon([(px, py),
                   (px - a * math.cos(ang - 0.45), py - a * math.sin(ang - 0.45)),
                   (px - a * math.cos(ang + 0.45), py - a * math.sin(ang + 0.45))],
                  fill="#F59E0B")
        d.rounded_rectangle((left - pad, top - pad / 2, left + bw + pad, top + bh + pad / 2),
                            radius=pad, fill="#0F172A", outline="#F59E0B", width=lw)
        d.text((left - box[0], top - box[1]), lab["tag"], font=font, fill="white")
    return out


# --------------------------------------------------------------------- PDF
def make_pdf(reports, company):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph,
                                    SimpleDocTemplate, Spacer)
    navy = colors.HexColor("#0F172A")
    title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, leading=22,
                           alignment=1, textColor=navy)
    sec = ParagraphStyle("s", fontName="Helvetica-Bold", fontSize=13, leading=20,
                         textColor=colors.white, backColor=navy, borderPadding=4,
                         spaceBefore=12, spaceAfter=12)
    cap = ParagraphStyle("c", fontName="Helvetica-Bold", fontSize=10, leading=14,
                         alignment=1, spaceBefore=5, spaceAfter=14)
    story = [Paragraph(escape(company), title),
             Paragraph(f"Daily Progress Report {date.today():%d-%m-%Y}", title)]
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


# ---------------------------------------------------------------------- UI
st.set_page_config(page_title="SiteTag", page_icon="🏗️", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
.stApp {background:#F8FAFC; color:#0F172A; font-family:'Inter',sans-serif;}
.hdr {background:#0F172A; color:white; padding:14px; border-radius:14px; text-align:center;
      font-size:24px; font-weight:700; margin-bottom:12px;}
.stButton button, .stDownloadButton button {background:#F59E0B; color:#0F172A; border:none;
      font-weight:600; border-radius:10px; min-height:46px;}
.st-key-wa a {background:#10B981 !important; color:white !important; border:none;}
</style><div class="hdr">🏗️ SiteTag</div>""", unsafe_allow_html=True)

ss = st.session_state
for k, v in {"uid": 0, "labels": [], "reports": [], "desc": "", "photo_id": None,
             "widget_n": 0}.items():
    ss.setdefault(k, v)

if "flash" in ss:
    st.success(ss.pop("flash"))

tab_new, tab_reports = st.tabs(["📸 New Report", f"📄 Today's Saved Reports ({len(ss.reports)})"])

with tab_new:
    st.subheader("1. Module")
    module = st.pills("Module", ["Infrastructure", "Structure"], default="Infrastructure",
                      label_visibility="collapsed") or "Infrastructure"

    st.subheader("2. Location")
    sector = st.pills("Sector / Block", ["Sector A", "Sector B", "Sector C", "Sector E", "MB01"]) or ""
    path = st.pills("Path / Unit", ["Road", "Street", "Driveway", "Part", "Culvert",
                                    "Masjid", "House"]) or ""
    number = st.select_slider("Number", options=list(range(1, 100)),
                              format_func=lambda n: f"{n:02d}")
    if module == "Infrastructure":
        side = st.pills("Side", ["Left Side", "Right Side"]) or ""
    else:
        side = st.pills("Floor Level", ["Basement", "Ground Floor", "First Floor",
                                        "Second Floor", "Third Floor", "Roof"]) or ""

    st.subheader("3. Photo")
    source = st.radio("Source", ["Gallery", "Camera"], horizontal=True,
                      label_visibility="collapsed")
    key = f"{source}_{ss.widget_n}"
    file = (st.camera_input("Photo", key=key) if source == "Camera" else
            st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], key=key))

    if file:
        if ss.photo_id != file.file_id:
            ss.photo_id, ss.labels = file.file_id, []
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        img.thumbnail((2400, 2400))

        c1, c2 = st.columns(2)
        if c1.button("✨ AI Auto-Label", use_container_width=True):
            try:
                with st.spinner("AI photo dekh raha hai..."):
                    ss.labels += ai_labels(img)
            except Exception as e:
                st.error(f"AI label nahi laga, manual add karein. ({e})")
        if c2.button("➕ Add Label", use_container_width=True):
            ss.labels.append(new_label())

        preview = st.empty()
        for lab in list(ss.labels):
            i = lab["id"]
            with st.expander(f"🏷️ {lab['tag']}"):
                lab["tag"] = st.text_input("Text", lab["tag"], key=f"tag{i}")
                lab["x"] = st.slider("Arrow left / right", 0, 100, lab["x"], key=f"x{i}")
                lab["y"] = st.slider("Arrow up / down", 0, 100, lab["y"], key=f"y{i}")
                lab["tx"] = st.slider("Label left / right", 0, 100, lab["tx"], key=f"tx{i}")
                lab["ty"] = st.slider("Label up / down", 0, 100, lab["ty"], key=f"ty{i}")
                if st.button("🗑️ Delete", key=f"del{i}"):
                    ss.labels.remove(lab)
                    st.rerun()
        labeled = draw_labels(img, ss.labels)
        preview.image(labeled, use_container_width=True)

        st.subheader("4. Description")
        audio = st.audio_input("🎤 Bol kar likhwayein", key=f"audio_{ss.widget_n}")
        b1, b2, b3 = st.columns(3)
        if b1.button("From Labels", use_container_width=True):
            tags = [l["tag"] for l in ss.labels if l["tag"].strip()]
            if tags:
                ss.desc = format_caption(" and ".join(tags), sector, path, number, side)
            else:
                st.warning("Pehle label lagayein")
        if b2.button("Voice to Text", use_container_width=True, disabled=audio is None):
            try:
                ss.desc = transcribe(audio)
            except Exception as e:
                st.error(f"Voice kaam nahi ki: {e}")
        if b3.button("🪄 Magic Auto-Fix", use_container_width=True):
            if ss.desc.strip():
                raw = ss.desc
                try:
                    raw = ai_fix(raw)
                except Exception as e:
                    st.info(f"AI ke baghair sirf rules lagaye hain. ({e})")
                ss.desc = format_caption(raw, sector, path, number, side)
            else:
                st.warning("Pehle kuch likhein")
        st.text_area("Description", key="desc", height=100)
        caption = format_caption(ss.desc, sector, path, number, side)
        if caption:
            st.markdown("**Official Caption**")
            st.code(caption, language=None, wrap_lines=True)

        st.subheader("5. Save and Share")
        out = io.BytesIO()
        labeled.save(out, "JPEG", quality=95)
        jpg = out.getvalue()
        st.download_button("🖼️ Save Picture", jpg, "sitetag.jpg", "image/jpeg",
                           use_container_width=True)
        if caption:
            with st.container(key="wa"):
                st.link_button("📲 WhatsApp Caption", "https://wa.me/?text=" + quote(caption),
                               use_container_width=True)
            st.caption("WhatsApp link sirf text bhejta hai, photo Save Picture se attach karein")
        if st.button("✅ Add to Today's Reports", use_container_width=True, disabled=not caption):
            ss.reports.append({"module": module, "caption": caption, "image": jpg})
            ss.labels, ss.photo_id = [], None
            ss.widget_n += 1
            del ss["desc"]
            ss.flash = "Report save ho gayi"
            st.rerun()

with tab_reports:
    if not ss.reports:
        st.info("Abhi koi report nahi. Browser refresh karne se list khali ho jati hai.")
    else:
        st.warning("Refresh se pehle PDF download kar lein")
        company = st.text_input("Company Name", "Company Name")
        chosen = []
        for n, r in enumerate(ss.reports):
            st.image(r["image"], width=220)
            if st.checkbox(r["caption"], value=True, key=f"pick{n}"):
                chosen.append(r)
        if chosen:
            st.download_button("📄 Generate Daily PDF Report", make_pdf(chosen, company),
                               f"SiteTag_{date.today()}.pdf", "application/pdf",
                               use_container_width=True)
