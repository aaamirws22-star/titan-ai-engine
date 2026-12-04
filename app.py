"""Titan AI engine on Railway.

A small FastAPI service that does the heavy processing the Netlify
Functions cannot (10s timeout, Node.js only, no system binaries):
  - /extract   : document text extraction (PDF / DOCX / PPTX / TXT,
                 LibreOffice fallback) — the phase that was paused on
                 Netlify because every deploy eats credit.
  - /chat      : long-timeout chat proxy for xKiro / CoArena (no 5s
                 engine cap; slow free models get up to ~60s).
  - /image     : image generation proxy (xKiro SenseNova async job,
                 polled here instead of a Netlify Background Function).
  - /voice/transcribe : speech-to-text with faster-whisper (tiny,
                 CPU int8) + ffmpeg for audio conversion.
  - /pdf       : server-side PDF export (WeasyPrint, Titan 2026-12-03):
                 Markdown -> styled A4 PDF with Vazirmatn, cover page,
                 headers/footers and page numbers — replaces the
                 browser window.print() path, which was unreliable
                 (blank PDFs on phones).
  - /word      : server-side Word export (python-docx, Titan 2026-12-04):
                 real .docx from the same Markdown as the PDF — cover,
                 styled RTL headings, real tables, page numbers.
  - /run      : sandboxed Python execution for the site's Live Canvas
                 (Titan 2026-11-29): runs user code in a subprocess
                 with a time limit, memory cap and clean environment,
                 returns stdout / stderr only.

Auth: every endpoint except /health requires the shared relay key in
the `x-relay-key` header. The key is the RELAY_KEY env var (set per
deploy); the Cloudflare Worker stores the same value in KV as
`railway-relay-key` and sends it. Provider API keys (xKiro / CoArena)
are passed per request in the JSON body, never stored here.
"""
import io
import json
import os
import re
import subprocess
import tempfile
import time

import asyncio
import base64
from urllib.parse import quote

import html as html_lib

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

RELAY_KEY = os.environ.get("RELAY_KEY", "")
XKIRO_URL = "https://api.xkiro.com/v1"
COARENA_URL = "https://coarena.ai/api/v1"
GROQ_URL = "https://api.groq.com/openai/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
FREEMODEL_URL = "https://freemodel.in/v1"
POLLINATIONS_TEXT_URL = "https://text.pollinations.ai"

app = FastAPI(title="titan-ai-engine")


def _check_key(x_relay_key: str | None):
    if not RELAY_KEY or x_relay_key != RELAY_KEY:
        raise HTTPException(status_code=401, detail="bad relay key")


@app.get("/health")
def health():
    return {"ok": True, "service": "titan-ai-engine"}


# ---------------------------------------------------------------- extract
@app.post("/extract")
async def extract(file: UploadFile = File(...), x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    data = await file.read()
    if not data:
        return JSONResponse({"ok": False, "error": "empty file"}, status_code=400)
    name = (file.filename or "").lower()
    text = ""
    try:
        if name.endswith(".pdf"):
            import pdfplumber

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                text = "\n".join((p.extract_text() or "") for p in pdf.pages)
        elif name.endswith(".docx"):
            from docx import Document

            doc = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs)
        elif name.endswith(".pptx"):
            from pptx import Presentation

            prs = Presentation(io.BytesIO(data))
            parts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        parts.append(shape.text_frame.text)
            text = "\n".join(parts)
        elif name.endswith((".txt", ".md", ".csv")):
            text = data.decode("utf-8", errors="ignore")
        else:
            return JSONResponse({"ok": False, "error": "unsupported file type"}, status_code=400)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)
    text = (text or "").strip()
    return {"ok": True, "text": text, "chars": len(text)}


# ---------------------------------------------------------------- chat
@app.post("/chat")
async def chat(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    provider = body.get("provider")
    model = body.get("model")
    messages = body.get("messages")
    api_key = body.get("api_key")
    max_tokens = int(body.get("max_tokens") or 4000)
    if provider not in ("xkiro", "coarena", "pollinations", "groq", "openrouter", "freemodel") or not model or not messages:
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    if provider != "pollinations" and not api_key:
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    # Pollinations text is keyless and has no OpenAI-compatible POST
    # that works reliably, so flatten the messages into one prompt
    # and use the GET endpoint (proven live). URL length is capped
    # by truncating the prompt.
    if provider == "pollinations":
        parts = []
        for m in messages:
            role = (m.get("role") or "user").lower()
            content = m.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(p.get("text") or "") for p in content if isinstance(p, dict)
                )
            content = str(content or "").strip()
            if not content:
                continue
            if role == "system":
                parts.append(content)
            elif role == "assistant":
                parts.append("Assistant: " + content)
            else:
                parts.append("User: " + content)
        prompt = "\n".join(parts).strip()
        if not prompt:
            return JSONResponse({"ok": False, "error": "empty prompt"}, status_code=400)
        prompt = prompt[:6000]
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                r = await client.get(
                    POLLINATIONS_TEXT_URL + "/" + quote(prompt) + "?model=" + quote(str(model)),
                    headers={"User-Agent": "Mozilla/5.0"},
                )
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=502)
        if r.status_code != 200:
            return JSONResponse({"ok": False, "error": f"HTTP {r.status_code}", "detail": r.text[:300]}, status_code=502)
        reply = r.text.strip()
        if not reply:
            return JSONResponse({"ok": False, "error": "empty reply"}, status_code=502)
        return {"ok": True, "reply": reply}
    bases = {
        "xkiro": XKIRO_URL,
        "coarena": COARENA_URL,
        "groq": GROQ_URL,
        "openrouter": OPENROUTER_URL,
        "freemodel": FREEMODEL_URL,
    }
    base = bases[provider]
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://ai.imtitan.dpdns.org"
        headers["X-Title"] = "Titan AI"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                base + "/chat/completions",
                headers=headers,
                json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7},
            )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=502)
    if r.status_code != 200:
        return JSONResponse({"ok": False, "error": f"HTTP {r.status_code}", "detail": r.text[:300]}, status_code=502)
    try:
        data = r.json()
        reply = data["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "bad provider response"}, status_code=502)
    if not reply or not str(reply).strip():
        return JSONResponse({"ok": False, "error": "empty reply"}, status_code=502)
    return {"ok": True, "reply": str(reply)}


# ---------------------------------------------------------------- convert
# Turn a markdown document (the AI's reply text) into a real binary
# file: PowerPoint (.pptx, python-pptx) or Excel (.xlsx, openpyxl).
# The Worker calls this from POST /api/convert and the page downloads
# the returned base64 as a file. Parsing is defensive: any markdown
# shape must produce a valid file, never a crash.
def _md_lines(text: str):
    return [ln.rstrip() for ln in (text or "").split("\n")]


def _clean_md(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text or "")
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.strip()


def _md_to_pptx(text: str, title: str) -> bytes:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def add_slide(heading: str, bullets: list[str], is_title: bool = False):
        slide = prs.slides.add_slide(blank)
        if is_title:
            box = slide.shapes.add_textbox(Inches(0.7), Inches(2.6), Inches(11.9), Inches(1.2))
            tf = box.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = heading
            p.font.size = Pt(40)
            p.font.bold = True
            if title and heading != title:
                sub = slide.shapes.add_textbox(Inches(0.7), Inches(4.0), Inches(11.9), Inches(0.8))
                stf = sub.text_frame
                stf.word_wrap = True
                sp = stf.paragraphs[0]
                sp.text = title
                sp.font.size = Pt(20)
            return
        hbox = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(11.9), Inches(0.9))
        htf = hbox.text_frame
        htf.word_wrap = True
        hp = htf.paragraphs[0]
        hp.text = heading
        hp.font.size = Pt(28)
        hp.font.bold = True
        if bullets:
            bbox = slide.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(11.5), Inches(5.4))
            btf = bbox.text_frame
            btf.word_wrap = True
            for i, b in enumerate(bullets):
                p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
                p.text = b
                p.font.size = Pt(18)
                p.space_after = Pt(8)
                p.level = 0

    slides: list[tuple[str, list[str]]] = []
    cur_head = ""
    cur_bullets: list[str] = []
    doc_title = (title or "").strip()
    for ln in _md_lines(text):
        s = ln.strip()
        if s.startswith("# "):
            if cur_head or cur_bullets:
                slides.append((cur_head, cur_bullets))
            cur_head = _clean_md(s[2:])
            cur_bullets = []
            if not doc_title:
                doc_title = cur_head
        elif s.startswith("## "):
            if cur_head or cur_bullets:
                slides.append((cur_head, cur_bullets))
            cur_head = _clean_md(s[3:])
            cur_bullets = []
        elif s.startswith("### "):
            cur_bullets.append(_clean_md(s[4:]))
        elif s.startswith("- ") or s.startswith("* "):
            cur_bullets.append(_clean_md(s[2:]))
        elif re.match(r"^\d+[.)]\s+", s):
            cur_bullets.append(_clean_md(re.sub(r"^\d+[.)]\s+", "", s)))
        elif s:
            cur_bullets.append(_clean_md(s))
    if cur_head or cur_bullets:
        slides.append((cur_head, cur_bullets))
    if not slides:
        slides = [(doc_title or "سند", [_clean_md(l) for l in _md_lines(text) if l.strip()][:20])]
    add_slide(doc_title or slides[0][0] or "سند", [], is_title=True)
    for head, bullets in slides:
        # Split long bullet lists across slides so nothing overflows.
        for i in range(0, max(1, len(bullets)), 8):
            add_slide(head if i == 0 else head + " (ادامه)", bullets[i:i + 8])
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def _md_to_xlsx(text: str, title: str) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "سند"
    lines = _md_lines(text)
    # Collect markdown tables first.
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # separator row
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    row = 1
    if title:
        ws.cell(row=row, column=1, value=_clean_md(title))
        row += 2
    if tables:
        for ti, table in enumerate(tables):
            if ti > 0:
                row += 1
            for r in table:
                for ci, cell in enumerate(r, start=1):
                    ws.cell(row=row, column=ci, value=_clean_md(cell))
                row += 1
    else:
        for ln in lines:
            s = _clean_md(ln)
            if s:
                ws.cell(row=row, column=1, value=s)
                row += 1
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


@app.post("/convert")
async def convert(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    fmt = (body.get("format") or "").lower()
    text = body.get("text") or ""
    title = (body.get("title") or "").strip() or "AI Document"
    if fmt not in ("pptx", "xlsx") or not str(text).strip():
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    try:
        if fmt == "pptx":
            data = _md_to_pptx(str(text), title)
            return {
                "ok": True,
                "filename": "ai-document.pptx",
                "mime": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "data": base64.b64encode(data).decode(),
            }
        data = _md_to_xlsx(str(text), title)
        return {
            "ok": True,
            "filename": "ai-document.xlsx",
            "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "data": base64.b64encode(data).decode(),
        }
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)



# ---------------------------------------------------------------- pdf (WeasyPrint)
# Server-side PDF export (Titan 2026-12-03, Gemini's design, implemented
# with the fixes noted in ~/workspace/your_files/gemini-pdf-weasyprint.md):
# the Worker's /api/pdf calls here with the doc Markdown; we return the PDF
# as base64 JSON (same convention as /convert). The browser print path stays
# as the page-side fallback if this endpoint fails.
PDF_CSS = """
@charset "UTF-8";
@page {
  size: A4 portrait;
  margin: 22mm 16mm 22mm 16mm;
  @top-right {
    content: string(doc-title);
    font-family: "Vazirmatn", sans-serif;
    font-size: 8.5pt;
    color: #64748b;
    border-bottom: 0.5pt solid #e2e8f0;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    width: 100%;
    text-align: right;
  }
  @top-left {
    content: "";
    border-bottom: 0.5pt solid #e2e8f0;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @bottom-left {
    content: "صفحه " counter(page) " از " counter(pages);
    font-family: "Vazirmatn", sans-serif;
    font-size: 8.5pt;
    font-weight: 600;
    color: #475569;
    border-top: 0.5pt solid #e2e8f0;
    padding-top: 4pt;
  }
}
@page cover {
  size: A4 portrait;
  margin: 0;
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}
@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  font-family: "Vazirmatn", sans-serif;
  font-size: 10.5pt;
  line-height: 1.85;
  color: #1e293b;
  background: #ffffff;
  direction: rtl;
  text-align: right;
}
.doc-title-source { string-set: doc-title attr(data-title); }
.cover-page {
  page: cover;
  page-break-after: always;
  width: 210mm;
  height: 297mm;
  padding: 28mm 22mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: linear-gradient(160deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
  color: #f8fafc;
}
.cover-badge {
  display: inline-block;
  padding: 5pt 12pt;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.25);
  font-size: 9pt;
  color: #e2e8f0;
  width: fit-content;
}
.cover-main { margin: auto 0; padding: 18pt 0; }
.cover-title {
  font-size: 24pt;
  font-weight: 800;
  line-height: 1.45;
  margin: 0 0 12pt 0;
  color: #ffffff;
}
.cover-subtitle {
  font-size: 12pt;
  line-height: 1.8;
  color: #cbd5e1;
  margin: 0;
  max-width: 92%;
}
.cover-meta {
  border-top: 1px solid rgba(255, 255, 255, 0.2);
  padding-top: 14pt;
  display: flex;
  justify-content: space-between;
  font-size: 9.5pt;
  color: #cbd5e1;
}
.content { width: 100%; }
h1, h2, h3, h4 {
  color: #0f172a;
  font-weight: 700;
  line-height: 1.45;
  break-after: avoid;
  page-break-after: avoid;
}
h1 {
  font-size: 17pt;
  margin: 18pt 0 10pt 0;
  padding-bottom: 5pt;
  border-bottom: 1.5pt solid #0d9488;
}
h2 { font-size: 13.5pt; margin: 16pt 0 8pt 0; color: #0f766e; }
h3 { font-size: 11.5pt; margin: 12pt 0 6pt 0; }
p { margin: 0 0 9pt 0; orphans: 3; widows: 3; }
ul, ol { margin: 6pt 0 12pt 0; padding-right: 18pt; padding-left: 0; }
li { margin-bottom: 5pt; }
li > ul, li > ol { margin-top: 4pt; margin-bottom: 4pt; }
blockquote {
  margin: 12pt 0;
  padding: 9pt 14pt;
  background: #f0fdfa;
  border-right: 3.5pt solid #0d9488;
  border-radius: 4pt;
  color: #134e4a;
  break-inside: avoid;
}
blockquote p:last-child { margin-bottom: 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 12pt 0 14pt 0;
  font-size: 9.2pt;
  line-height: 1.6;
  break-inside: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th {
  background: #0f172a;
  color: #ffffff;
  font-weight: 700;
  padding: 7pt 8pt;
  border: 0.6pt solid #0f172a;
  text-align: right;
}
td { padding: 6.5pt 8pt; border: 0.6pt solid #cbd5e1; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f8fafc; }
.ltr, [dir="ltr"] { direction: ltr; unicode-bidi: isolate; text-align: left; }
code {
  direction: ltr;
  unicode-bidi: isolate;
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  color: #be123c;
  padding: 1.5pt 4pt;
  border-radius: 3pt;
}
pre {
  direction: ltr;
  unicode-bidi: isolate;
  text-align: left;
  background: #0f172a;
  color: #e2e8f0;
  padding: 10pt 12pt;
  border-radius: 6pt;
  margin: 10pt 0 14pt 0;
  font-size: 8.5pt;
  line-height: 1.55;
  white-space: pre-wrap;
  word-break: break-word;
  break-inside: avoid;
}
pre code { background: transparent; color: inherit; padding: 0; border-radius: 0; font-size: inherit; }
body.lang-en { direction: ltr; text-align: left; }
body.lang-en h1, body.lang-en h2, body.lang-en h3, body.lang-en th, body.lang-en td { text-align: left; }
body.lang-en blockquote { border-right: none; border-left: 3.5pt solid #0d9488; }
"""


# Accent colour presets for the PDF template (Titan 2026-12-04: when the
# user revises a document they can ask to change its colours). The Worker
# sends an accent key; unknown keys fall back to teal. Tokens replaced in
# PDF_CSS: #0d9488 (main), #0f766e (dark), #f0fdfa (soft bg), #134e4a
# (soft text). The navy #0f172a (table headers, cover, code blocks) is
# part of the base design and is never replaced.
ACCENTS = {
    "teal": {"main": "#0d9488", "dark": "#0f766e", "soft": "#f0fdfa", "text": "#134e4a"},
    "blue": {"main": "#1d4ed8", "dark": "#1e40af", "soft": "#eff6ff", "text": "#1e3a8a"},
    "red": {"main": "#dc2626", "dark": "#991b1b", "soft": "#fef2f2", "text": "#7f1d1d"},
    "green": {"main": "#16a34a", "dark": "#166534", "soft": "#f0fdf4", "text": "#14532d"},
    "purple": {"main": "#7c3aed", "dark": "#5b21b6", "soft": "#f5f3ff", "text": "#4c1d95"},
    "orange": {"main": "#ea580c", "dark": "#9a3412", "soft": "#fff7ed", "text": "#7c2d12"},
    "pink": {"main": "#db2777", "dark": "#9d174d", "soft": "#fdf2f8", "text": "#831843"},
    "dark": {"main": "#334155", "dark": "#0f172a", "soft": "#f1f5f9", "text": "#1e293b"},
}



# ---------------------------------------------------------------- custom PDF styles
# Live style editor (Titan 2026-12-04): the user changes the PDF's look
# in the chat (colour board + style prompt) and sees the preview update
# instantly; on confirm the Worker sends the chosen style here and the
# PDF is built with it. style keys: heading, text, background,
# tableHeader, accent — all #rrggbb. The accent drives the four accent
# tokens (main/dark/soft/text) by mixing; the other keys are CSS
# overrides appended after PDF_CSS. The page-side preview duplicates
# this math in JS (same mix + luminance) so preview == PDF.
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _clean_style(style):
    if not isinstance(style, dict):
        return {}
    out = {}
    for k in ("heading", "text", "background", "tableHeader", "accent"):
        v = style.get(k)
        if isinstance(v, str) and _HEX_RE.match(v.strip()):
            out[k] = v.strip().lower()
    return out


def _mix_hex(h1, h2, t):
    a = [int(h1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(h2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join("%02x" % round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _luminance(hexcolor):
    r = int(hexcolor[1:3], 16)
    g = int(hexcolor[3:5], 16)
    b = int(hexcolor[5:7], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _style_css(accent, style):
    style = _clean_style(style)
    a = ACCENTS.get((accent or "teal").lower(), ACCENTS["teal"])
    if "accent" in style:
        ac = style["accent"]
        a = {
            "main": ac,
            "dark": _mix_hex(ac, "#000000", 0.35),
            "soft": _mix_hex(ac, "#ffffff", 0.93),
            "text": _mix_hex(ac, "#000000", 0.55),
        }
    css = PDF_CSS
    css = css.replace("#0d9488", a["main"]).replace("#0f766e", a["dark"])
    css = css.replace("#f0fdfa", a["soft"]).replace("#134e4a", a["text"])
    if not style:
        return css
    extra = []
    if "background" in style:
        extra.append("html,body{background:%s;}" % style["background"])
    if "text" in style:
        extra.append("html,body{color:%s;}" % style["text"])
    if "heading" in style:
        extra.append("h1,h2,h3,h4{color:%s;}h1{border-bottom-color:%s;}" % (style["heading"], style["heading"]))
    if "tableHeader" in style:
        extra.append("th{background:%s;border-color:%s;}" % (style["tableHeader"], style["tableHeader"]))
    bg = style.get("background", "#ffffff")
    zebra = _mix_hex(bg, "#ffffff", 0.07) if _luminance(bg) < 128 else a["soft"]
    extra.append("tbody tr:nth-child(even) td{background:%s;}" % zebra)
    return css + "\n" + "\n".join(extra)


def _accent_css(accent: str) -> str:
    a = ACCENTS.get((accent or "teal").lower(), ACCENTS["teal"])
    css = PDF_CSS
    css = css.replace("#0d9488", a["main"]).replace("#0f766e", a["dark"])
    css = css.replace("#f0fdfa", a["soft"]).replace("#134e4a", a["text"])
    return css


def _pdf_html(title: str, subtitle: str, author: str, date_label: str, body_html: str, lang: str, accent: str = "teal", style=None) -> str:
    t = html_lib.escape(title or "AI Document")
    st = html_lib.escape(subtitle or "")
    au = html_lib.escape(author or "دستیار هوشمند")
    dt = html_lib.escape(date_label or "")
    is_en = (lang or "fa").lower().startswith("en")
    lang_class = "lang-en" if is_en else ""
    lang_attr = "en" if is_en else "fa"
    dir_attr = "ltr" if is_en else "rtl"
    cover = (
        '<section class="cover-page">'
        '<div class="cover-badge">گزارش و مقاله تخصصی</div>'
        '<div class="cover-main">'
        '<h1 class="cover-title">' + t + "</h1>"
        + ('<p class="cover-subtitle">' + st + "</p>" if st else "")
        + "</div>"
        '<div class="cover-meta"><span>' + au + "</span><span>" + dt + "</span></div>"
        "</section>"
    )
    return (
        "<!DOCTYPE html>"
        '<html lang="' + lang_attr + '" dir="' + dir_attr + '">'
        '<head><meta charset="utf-8"><style>' + _style_css(accent, style) + '</style></head>'
        '<body class="' + lang_class + '">'
        + cover
        + '<main class="content doc-title-source" data-title="' + t + '">'
        + body_html
        + "</main></body></html>"
    )


def _render_pdf_bytes(text: str, title: str, subtitle: str, author: str, date_label: str, lang: str, accent: str = "teal", style=None) -> bytes:
    import markdown as md_lib
    from weasyprint import HTML as WeasyHTML
    # Models often put a bold meta line right after the title
    # ("**نویسنده:** ...") which becomes the subtitle — strip the
    # Markdown markers so the cover never shows literal ** (2026-12-04).
    title = _clean_md(title or "")
    subtitle = _clean_md(subtitle or "")
    body_html = md_lib.markdown(text, extensions=["fenced_code", "tables", "nl2br"])
    full_html = _pdf_html(title, subtitle, author, date_label, body_html, lang, accent, style)
    return WeasyHTML(string=full_html).write_pdf()


@app.post("/pdf")
async def pdf(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    text = str(body.get("markdown_text") or body.get("text") or "")
    if not text.strip():
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    title = (str(body.get("title") or "").strip() or "AI Document")
    subtitle = str(body.get("subtitle") or "")
    author = str(body.get("author") or "")
    date_label = str(body.get("date_label") or "")
    lang = str(body.get("lang") or "fa")
    accent = str(body.get("accent") or "teal")
    style = body.get("style") if isinstance(body.get("style"), dict) else None
    try:
        data = _render_pdf_bytes(text, title, subtitle, author, date_label, lang, accent, style)
        return {
            "ok": True,
            "filename": "article.pdf",
            "mime": "application/pdf",
            "data": base64.b64encode(data).decode(),
        }
    except ImportError as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "pdf engine unavailable: " + str(e)[:200]}, status_code=500)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)


# PDF page images for the preview (Titan 2026-12-04): Samsung Browser has
# no PDF viewer, so an <embed> shows a puzzle placeholder and nothing
# else. The chat preview and the full view therefore show the real PDF as
# page images (PNG via pdftoppm, already in the image for pdftotext) -
# the same PDF the download produces, readable in every browser. The
# Worker sends the card's own Markdown, so the preview is always that
# card's doc. Rendered pages are cached in memory by content hash, so a
# card preview + its full view (or a resumed chat) do not re-render.
_PDF_PAGES_CACHE: dict = {}


@app.post("/pdf-pages")
async def pdf_pages(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    text = str(body.get("markdown_text") or body.get("text") or "")
    if not text.strip():
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    title = (str(body.get("title") or "").strip() or "AI Document")
    subtitle = str(body.get("subtitle") or "")
    author = str(body.get("author") or "")
    date_label = str(body.get("date_label") or "")
    lang = str(body.get("lang") or "fa")
    accent = str(body.get("accent") or "teal")
    style = body.get("style") if isinstance(body.get("style"), dict) else None
    import hashlib
    cache_key = hashlib.sha256(
        (text + "\n" + title + "\n" + subtitle + "\n" + lang + "\n" + accent + "\n" + json.dumps(style or {}, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    cached = _PDF_PAGES_CACHE.get(cache_key)
    if cached is not None:
        return {"ok": True, "pages": cached, "page_count": len(cached), "filename": "article.pdf"}
    try:
        data = _render_pdf_bytes(text, title, subtitle, author, date_label, lang, accent, style)
    except ImportError as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "pdf engine unavailable: " + str(e)[:200]}, status_code=500)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)
    try:
        import glob
        with tempfile.TemporaryDirectory() as td:
            pdf_path = os.path.join(td, "doc.pdf")
            with open(pdf_path, "wb") as f:
                f.write(data)
            prefix = os.path.join(td, "page")
            r = subprocess.run(["pdftoppm", "-png", "-r", "130", pdf_path, prefix],
                               capture_output=True, timeout=120)
            if r.returncode != 0:
                return JSONResponse({"ok": False, "error": "pdftoppm failed: " + (r.stderr or b"").decode("utf-8", "replace")[:200]}, status_code=500)
            files = sorted(glob.glob(prefix + "-*.png"))[:40]
            if not files:
                return JSONResponse({"ok": False, "error": "no pages rendered"}, status_code=500)
            pages = []
            for fp in files:
                with open(fp, "rb") as f:
                    pages.append(base64.b64encode(f.read()).decode())
        if len(_PDF_PAGES_CACHE) >= 20:
            _PDF_PAGES_CACHE.clear()
        _PDF_PAGES_CACHE[cache_key] = pages
        return {"ok": True, "pages": pages, "page_count": len(pages), "filename": "article.pdf"}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)



# ---------------------------------------------------------------- word (python-docx)
# Server-side Word export (Titan 2026-12-04): the old page-side Word
# download was an HTML file renamed to .doc — Word opened it, but it
# was not a real .docx and had no proper styles or tables. This builds
# a real high-quality .docx from the same Markdown as the PDF: cover,
# styled RTL headings in the accent colour, real Word tables with a
# shaded header row, lists, code blocks, and page numbers in the
# footer. PDF stays the default; Word is only offered when the user
# explicitly asks for it (the page gates the Word button on an explicit
# Word request). Same contract as /pdf: {markdown_text, title,
# subtitle, author, date_label, lang, accent} -> base64 .docx.
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _docx_rgb(hexcolor):
    from docx.shared import RGBColor
    h = (hexcolor or "#000000").lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _docx_set_font(run, name="Vazirmatn", size=None, bold=None, color=None, italic=None):
    from docx.shared import Pt
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = _docx_rgb(color)


def _docx_bidi(p, rtl=True, align=None):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    pPr = p._p.get_or_add_pPr()
    bidi = pPr.find(qn("w:bidi"))
    if bidi is None:
        bidi = OxmlElement("w:bidi")
        pPr.append(bidi)
    bidi.set(qn("w:val"), "1" if rtl else "0")
    if align is not None:
        p.alignment = align
    elif rtl:
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def _docx_shade_p(p, hexcolor):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), (hexcolor or "#FFFFFF").lstrip("#"))
    pPr.append(shd)


def _docx_border_bottom(p, hexcolor, size="18"):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), (hexcolor or "#000000").lstrip("#"))
    pBdr.append(bottom)
    pPr.append(pBdr)


def _docx_cell_shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), (hexcolor or "#FFFFFF").lstrip("#"))
    tcPr.append(shd)


def _docx_add_field(paragraph, instr, placeholder="1"):
    run = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    run._r.append(fld)
    run2 = paragraph.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    run2._r.append(it)
    run3 = paragraph.add_run()
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    run3._r.append(fld2)
    paragraph.add_run(placeholder)
    run5 = paragraph.add_run()
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run5._r.append(fld3)


def _docx_add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rStyle = OxmlElement("w:rStyle")
    rStyle.set(qn("w:val"), "Hyperlink")
    rPr.append(rStyle)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hl.append(run)
    paragraph._p.append(hl)


_INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def _docx_add_inline(p, text, font="Vazirmatn", size=12, color=None, bold=False):
    for part in _INLINE_RE.split(text or ""):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = p.add_run(part[2:-2])
            _docx_set_font(r, font, size, True, color)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1])
            _docx_set_font(r, font, size, bold, color, italic=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = p.add_run(part[1:-1])
            _docx_set_font(r, "Consolas", max(size - 1, 9), bold, color)
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            label = part[1:part.index("]")]
            url = part[part.index("(") + 1:-1]
            _docx_add_hyperlink(p, label, url)
        else:
            r = p.add_run(part)
            _docx_set_font(r, font, size, bold, color)


def _docx_add_table(doc, rows, rtl, acc):
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Pt
    if not rows:
        return
    header = rows[0]
    body_rows = rows[1:]
    table = doc.add_table(rows=1 + len(body_rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    tblPr = table._tbl.tblPr
    bidi = OxmlElement("w:bidiVisual")
    tblPr.append(bidi)
    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    for ci, cell_text in enumerate(header):
        cell = hdr.cells[ci]
        _docx_cell_shade(cell, acc["main"])
        cell.text = ""
        p = cell.paragraphs[0]
        _docx_bidi(p, rtl)
        r = p.add_run(_clean_md(cell_text))
        _docx_set_font(r, "Vazirmatn", 10.5, True, "#FFFFFF")
    for ri, row in enumerate(body_rows):
        tr = table.rows[ri + 1]
        for ci in range(len(header)):
            cell = tr.cells[ci]
            txt = _clean_md(row[ci]) if ci < len(row) else ""
            if ri % 2 == 1:
                _docx_cell_shade(cell, acc["soft"])
            cell.text = ""
            p = cell.paragraphs[0]
            _docx_bidi(p, rtl)
            r = p.add_run(txt)
            _docx_set_font(r, "Vazirmatn", 10.5, False, "#1f1f1f")
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def _md_to_docx(text, title, subtitle, author, date_label, lang, accent="teal"):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    # Same subtitle/title cleaning as the PDF path (2026-12-04): a bold
    # meta line ("**نویسنده:** ...") after the title must not leak
    # literal ** into the cover.
    title = _clean_md(title or "")
    subtitle = _clean_md(subtitle or "")
    acc = ACCENTS.get((accent or "teal").lower(), ACCENTS["teal"])
    rtl = not (lang or "fa").lower().startswith("en")
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.2)
    normal = doc.styles["Normal"]
    normal.font.name = "Vazirmatn"
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.9
    # header: doc title, small grey (mirrors the PDF top margin)
    hp = section.header.paragraphs[0]
    _docx_bidi(hp, rtl)
    hr = hp.add_run(title or "")
    _docx_set_font(hr, "Vazirmatn", 9, False, "#64748b")
    _docx_border_bottom(hp, "#e2e8f0", "6")
    # footer: page numbers only, no AI credit (matches the PDF)
    fp = section.footer.paragraphs[0]
    _docx_bidi(fp, rtl, align=WD_ALIGN_PARAGRAPH.LEFT)
    fr = fp.add_run("صفحه " if rtl else "Page ")
    _docx_set_font(fr, "Vazirmatn", 9, False, "#475569")
    _docx_add_field(fp, "PAGE", "1")
    fr2 = fp.add_run(" از " if rtl else " of ")
    _docx_set_font(fr2, "Vazirmatn", 9, False, "#475569")
    _docx_add_field(fp, "NUMPAGES", "1")
    # cover
    kp = doc.add_paragraph()
    _docx_bidi(kp, rtl)
    kr = kp.add_run("گزارش و مقاله تخصصی")
    _docx_set_font(kr, "Vazirmatn", 12, True, acc["main"])
    tp = doc.add_paragraph()
    _docx_bidi(tp, rtl)
    tr = tp.add_run(title or "AI Document")
    _docx_set_font(tr, "Vazirmatn", 28, True, "#1f1f1f")
    rp = doc.add_paragraph()
    _docx_border_bottom(rp, acc["main"], "24")
    if subtitle:
        sp = doc.add_paragraph()
        _docx_bidi(sp, rtl)
        sr = sp.add_run(subtitle)
        _docx_set_font(sr, "Vazirmatn", 13, False, "#475569")
    mp = doc.add_paragraph()
    _docx_bidi(mp, rtl)
    meta = (author or "دستیار هوشمند") + (("  •  " + date_label) if date_label else "")
    mr = mp.add_run(meta)
    _docx_set_font(mr, "Vazirmatn", 11, False, "#64748b")
    doc.add_page_break()
    # body: line-based Markdown walk (same shapes as _md_to_xlsx/_pdf)
    lines = _md_lines(text)
    i = 0
    in_code = False
    code_buf = []
    para_buf = []

    def flush_para():
        if para_buf:
            joined = re.sub(r"<[^>]*>", "", " ".join(para_buf)).strip()
            if joined:
                p = doc.add_paragraph()
                _docx_bidi(p, rtl)
                _docx_add_inline(p, joined, size=12)
            para_buf.clear()

    def flush_code():
        if not code_buf:
            return
        tbl = doc.add_table(rows=1, cols=1)
        tbl.style = "Table Grid"
        cell = tbl.rows[0].cells[0]
        _docx_cell_shade(cell, "#f8f9fa")
        cell.text = ""
        first = True
        for cl in code_buf:
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            _docx_bidi(p, False, align=WD_ALIGN_PARAGRAPH.LEFT)
            r = p.add_run(cl if cl else " ")
            _docx_set_font(r, "Consolas", 10, False, "#1f1f1f")
            p.paragraph_format.space_after = Pt(1)
        doc.add_paragraph().paragraph_format.space_after = Pt(4)
        code_buf.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush_para()
            in_code = not in_code
            if not in_code:
                flush_code()
            i += 1
            continue
        if in_code:
            code_buf.append(ln)
            i += 1
            continue
        if s.startswith("|") and s.endswith("|"):
            flush_para()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells):
                    i += 1
                    continue
                rows.append(cells)
                i += 1
            _docx_add_table(doc, rows, rtl, acc)
            continue
        if s.startswith("# "):
            flush_para()
            p = doc.add_paragraph()
            _docx_bidi(p, rtl)
            r = p.add_run(re.sub(r"<[^>]*>", "", _clean_md(s[2:])))
            _docx_set_font(r, "Vazirmatn", 20, True, acc["main"])
            _docx_border_bottom(p, acc["main"], "12")
            i += 1
            continue
        if s.startswith("## "):
            flush_para()
            p = doc.add_paragraph()
            _docx_bidi(p, rtl)
            r = p.add_run(re.sub(r"<[^>]*>", "", _clean_md(s[3:])))
            _docx_set_font(r, "Vazirmatn", 16, True, acc["dark"])
            _docx_border_bottom(p, acc["dark"], "8")
            i += 1
            continue
        if s.startswith("### ") or s.startswith("#### "):
            flush_para()
            lvl = 4 if s.startswith("#### ") else 3
            p = doc.add_paragraph()
            _docx_bidi(p, rtl)
            r = p.add_run(re.sub(r"<[^>]*>", "", _clean_md(s[lvl + 1:])))
            _docx_set_font(r, "Vazirmatn", 13.5, True, "#1f1f1f")
            i += 1
            continue
        if s in ("---", "***", "___"):
            flush_para()
            p = doc.add_paragraph()
            _docx_border_bottom(p, "#dadce0", "6")
            i += 1
            continue
        if s.startswith("> "):
            flush_para()
            p = doc.add_paragraph()
            _docx_bidi(p, rtl)
            _docx_add_inline(p, re.sub(r"<[^>]*>", "", s[2:]), size=12, color="#475569")
            i += 1
            continue
        m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", ln)
        if m:
            flush_para()
            indent = len(m.group(1))
            ordered = bool(re.match(r"^\d+[.)]$", m.group(2)))
            style = "List Number" if ordered else "List Bullet"
            p = doc.add_paragraph(style=style)
            _docx_bidi(p, rtl)
            p.paragraph_format.left_indent = Cm(0.6 + indent * 0.3)
            _docx_add_inline(p, re.sub(r"<[^>]*>", "", m.group(3)), size=12)
            i += 1
            continue
        if not s:
            flush_para()
            i += 1
            continue
        para_buf.append(s)
        i += 1
    flush_para()
    flush_code()
    doc.core_properties.title = title or "AI Document"
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


@app.post("/word")
async def word(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    text = str(body.get("markdown_text") or body.get("text") or "")
    if not text.strip():
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    title = (str(body.get("title") or "").strip() or "AI Document")
    subtitle = str(body.get("subtitle") or "")
    author = str(body.get("author") or "")
    date_label = str(body.get("date_label") or "")
    lang = str(body.get("lang") or "fa")
    accent = str(body.get("accent") or "teal")
    try:
        data = _md_to_docx(text, title, subtitle, author, date_label, lang, accent)
        return {
            "ok": True,
            "filename": "article.docx",
            "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "data": base64.b64encode(data).decode(),
        }
    except ImportError as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "word engine unavailable: " + str(e)[:200]}, status_code=500)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)


# ---------------------------------------------------------------- doc (background)
# The Cloudflare Worker cannot run a long doc generation in the
# background reliably (its waitUntil is cut off on the free plan), so
# the Worker kicks the job off here and the page polls the Worker.
# POST /doc returns immediately (202); the generation runs in a
# BackgroundTask (each model gets up to 60s) and POSTs the finished
# doc back to the Worker's /api/doc-result with the shared relay key.
# The Worker passes: sessionId, prompt, system (DOC_SYSTEM), history,
# an optional binary attachment (extracted here first), the provider
# keys, and callback_url + relay_key for the POST-back.
DOC_BG_MODELS = [
    ("freemodel", "gpt-6.2-astra"),
    ("coarena", "gemini-3-8-flash"),
    ("freemodel", "claude-haiku-5.5"),
    ("freemodel", "grok-4.7"),
    ("coarena", "gpt-6-luna"),
    ("xkiro", "qwen/qwen3.8-max:free"),
    ("coarena", "deepseek-v4-1-flash-1017"),
    ("xkiro", "cohere/command-a-plus"),
]


def _extract_bytes(data: bytes, name: str) -> str:
    name = (name or "").lower()
    if name.endswith(".pdf"):
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".pptx"):
        from pptx import Presentation

        prs = Presentation(io.BytesIO(data))
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
        return "\n".join(parts)
    if name.endswith((".txt", ".md", ".csv")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("unsupported file type")


async def _run_doc_job(body: dict):
    session_id = body.get("sessionId")
    callback_url = body.get("callback_url")
    relay_key = body.get("relay_key") or RELAY_KEY
    system = body.get("system") or ""
    prompt = body.get("prompt") or ""
    history = body.get("history") or []
    xkiro_key = body.get("xkiro_key") or ""
    coarena_keys = body.get("coarena_keys") or []
    freemodel_keys = body.get("freemodel_keys") or []
    # Stale-status fix + quality tiers (Titan 2026-12-03): the Worker
    # mints a job_id per request and passes the tier's model chain,
    # max tokens and per-model timeout; all are echoed in the callback.
    job_id = body.get("job_id") or ""
    doc_models = body.get("doc_models") or None
    doc_max_tokens = int(body.get("doc_max_tokens") or 8192)
    doc_timeout = float(body.get("doc_timeout") or 60)
    reply = None
    via = None
    error = None
    # Build the messages. A binary attachment is extracted here first;
    # a text attachment (or none) is appended as context.
    try:
        att = body.get("attachment")
        ctx_text = ""
        if att and isinstance(att, dict) and att.get("data"):
            raw = base64.b64decode(att["data"])
            mime = (att.get("mime") or "").lower()
            name = att.get("name") or "file"
            if mime in ("application/pdf", "application/msword",
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "application/vnd.ms-powerpoint",
                        "application/vnd.openxmlformats-officedocument.presentationml.presentation"):
                ctx_text = _extract_bytes(raw, name).strip()
            elif mime.startswith("text/") or name.lower().endswith((".txt", ".md", ".csv")):
                ctx_text = raw.decode("utf-8", errors="ignore").strip()
            if not ctx_text:
                raise ValueError("could not read the attached file")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        for h in history:
            role = h.get("role")
            parts = h.get("parts") or []
            text = parts[0].get("text") if parts and isinstance(parts[0], dict) else ""
            if role in ("user", "model") and text:
                messages.append({"role": "user" if role == "user" else "assistant", "content": text})
        user_content = prompt
        if ctx_text:
            user_content = prompt + "\n\n[متن فایل پیوست:]\n" + ctx_text
        messages.append({"role": "user", "content": user_content})
        # Try the models in order, up to 60s each. Titan 2026-11-30:
        # when the user manually picked a model, the Worker sends it as
        # first_provider/first_model/first_api_key — try it FIRST, then
        # the DOC_BG_MODELS chain (deduplicated). via matches the
        # Worker's siteModel format (plain id for xkiro/coarena,
        # provider:model otherwise).
        attempts = []
        first_provider = body.get("first_provider") or ""
        first_model = body.get("first_model") or ""
        first_api_key = body.get("first_api_key") or ""
        if first_provider and first_model:
            attempts.append((first_provider, first_model, first_api_key))
        for provider, model in (doc_models or DOC_BG_MODELS):
            if (provider, model) in [(p, m) for p, m, _ in attempts]:
                continue
            attempts.append((provider, model, None))
        ci = 0
        for provider, model, fixed_key in attempts:
            if provider == "pollinations":
                parts = []
                for m in messages:
                    role = (m.get("role") or "user").lower()
                    content = str(m.get("content") or "").strip()
                    if not content:
                        continue
                    if role == "system":
                        parts.append(content)
                    elif role == "assistant":
                        parts.append("Assistant: " + content)
                    else:
                        parts.append("User: " + content)
                flat = "\n".join(parts).strip()[:6000]
                if not flat:
                    continue
                try:
                    async with httpx.AsyncClient(timeout=doc_timeout) as client:
                        r = await client.get(
                            POLLINATIONS_TEXT_URL + "/" + quote(flat) + "?model=" + quote(str(model)),
                            headers={"User-Agent": "Mozilla/5.0"},
                        )
                    if r.status_code == 200 and r.text.strip():
                        reply = r.text.strip()
                        via = "pollinations:" + model
                        break
                except Exception:  # noqa: BLE001
                    continue
                continue
            if provider == "coarena":
                if fixed_key:
                    api_key = fixed_key
                elif coarena_keys:
                    api_key = coarena_keys[ci % len(coarena_keys)]
                    ci += 1
                else:
                    continue
            elif provider == "freemodel":
                if fixed_key:
                    api_key = fixed_key
                elif freemodel_keys:
                    api_key = freemodel_keys[ci % len(freemodel_keys)]
                    ci += 1
                else:
                    continue
            elif provider == "xkiro":
                api_key = fixed_key if fixed_key else xkiro_key
            else:
                api_key = fixed_key
            if not api_key:
                continue
            if provider not in ("xkiro", "coarena", "groq", "openrouter", "freemodel"):
                continue
            base = {"xkiro": XKIRO_URL, "coarena": COARENA_URL, "groq": GROQ_URL, "openrouter": OPENROUTER_URL, "freemodel": FREEMODEL_URL}[provider]
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://ai.imtitan.dpdns.org"
                headers["X-Title"] = "Titan AI"
            try:
                async with httpx.AsyncClient(timeout=doc_timeout) as client:
                    r = await client.post(
                        base + "/chat/completions",
                        headers=headers,
                        json={"model": model, "messages": messages, "max_tokens": doc_max_tokens, "temperature": 0.7},
                    )
                if r.status_code == 200:
                    data = r.json()
                    text = data["choices"][0]["message"]["content"]
                    if text and str(text).strip():
                        reply = str(text)
                        via = model if provider in ("xkiro", "coarena") else provider + ":" + model
                        break
            except Exception:  # noqa: BLE001
                continue
        # first_failed: the reply came from a different model than the
        # manually picked first one (auto mode has no first model, so
        # it is never set there).
        first_failed = False
        if reply and first_provider and first_model:
            first_site = first_model if first_provider in ("xkiro", "coarena") else first_provider + ":" + first_model
            if via != first_site:
                first_failed = True
        if not reply:
            error = "ساخت سند ناموفق بود."
    except Exception as e:  # noqa: BLE001
        error = str(e)[:300]
    payload = {"sessionId": session_id, "job_id": job_id}
    if reply:
        # Stage 2: formatting — the text is ready. Tell the Worker so
        # the page shows "متن PDF آماده شد، دارم روی فونت و تدوین کار
        # می‌کنم…", then post the finished doc a moment later.
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await client.post(
                    callback_url,
                    headers={"Content-Type": "application/json", "x-relay-key": relay_key},
                    json={"sessionId": session_id, "job_id": job_id, "status": "formatting"},
                )
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(2)
        payload["reply"] = reply
        payload["via"] = via
        if first_failed:
            payload["first_failed"] = True
    else:
        payload["error"] = error or "ساخت سند ناموفق بود."
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(
                callback_url,
                headers={"Content-Type": "application/json", "x-relay-key": relay_key},
                json=payload,
            )
    except Exception:  # noqa: BLE001
        pass


@app.post("/doc")
async def doc(body: dict, background_tasks: BackgroundTasks, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    if not body.get("sessionId") or not body.get("prompt") or not body.get("callback_url"):
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    background_tasks.add_task(_run_doc_job, body)
    return {"ok": True, "accepted": True}


# ---------------------------------------------------------------- chat-job
# Background single-model chat (Titan 2026-11-30): a heavy answer can
# take minutes, longer than one Worker request budget (~28s), so the
# Worker kicks this off and the page polls /api/chat-status while the
# model thinks. Same pattern as /doc. One provider+model per job
# (the user's selected model); CoArena tries up to 2 keys.
async def _run_chat_job(body: dict):
    session_id = body.get("sessionId")
    callback_url = body.get("callback_url")
    relay_key = body.get("relay_key") or RELAY_KEY
    provider = body.get("provider")
    model = body.get("model")
    messages = body.get("messages") or []
    max_tokens = int(body.get("max_tokens") or 4000)
    # Stale-status fix + quality tiers (Titan 2026-12-03): echo the
    # Worker's job_id in the callback; pro tier gets a longer timeout.
    job_id = body.get("job_id") or ""
    timeout_s = float(body.get("timeout_s") or 150)
    api_key = body.get("api_key") or ""
    coarena_keys = body.get("coarena_keys") or []
    reply = None
    via = None
    error = None
    started = time.time()
    try:
        if provider not in ("xkiro", "coarena", "pollinations", "groq", "openrouter", "freemodel") or not model or not messages:
            raise ValueError("bad chat job")
        keys = coarena_keys[:2] if provider == "coarena" else [api_key]
        if provider != "pollinations" and not any(keys):
            raise ValueError("missing api key")
        for key in keys:
            if provider == "pollinations":
                parts = []
                for m in messages:
                    role = (m.get("role") or "user").lower()
                    content = m.get("content")
                    if isinstance(content, list):
                        content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
                    content = str(content or "").strip()
                    if not content:
                        continue
                    if role == "system":
                        parts.append(content)
                    elif role == "assistant":
                        parts.append("Assistant: " + content)
                    else:
                        parts.append("User: " + content)
                prompt = "\n".join(parts).strip()[:6000]
                if not prompt:
                    raise ValueError("empty prompt")
                try:
                    async with httpx.AsyncClient(timeout=timeout_s) as client:
                        r = await client.get(
                            POLLINATIONS_TEXT_URL + "/" + quote(prompt) + "?model=" + quote(str(model)),
                            headers={"User-Agent": "Mozilla/5.0"},
                        )
                    if r.status_code == 200 and r.text.strip():
                        reply = r.text.strip()
                        via = model
                        break
                    error = f"HTTP {r.status_code}"
                except Exception as e:  # noqa: BLE001
                    error = str(e)[:300]
            else:
                base = {"xkiro": XKIRO_URL, "coarena": COARENA_URL, "groq": GROQ_URL, "openrouter": OPENROUTER_URL, "freemodel": FREEMODEL_URL}[provider]
                headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
                if provider == "openrouter":
                    headers["HTTP-Referer"] = "https://ai.imtitan.dpdns.org"
                    headers["X-Title"] = "Titan AI"
                try:
                    async with httpx.AsyncClient(timeout=timeout_s) as client:
                        r = await client.post(
                            base + "/chat/completions",
                            headers=headers,
                            json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7},
                        )
                    if r.status_code == 200:
                        data = r.json()
                        text = data["choices"][0]["message"]["content"]
                        if text and str(text).strip():
                            reply = str(text)
                            via = model
                            break
                        error = "empty reply"
                    else:
                        error = f"HTTP {r.status_code}: " + r.text[:200]
                except Exception as e:  # noqa: BLE001
                    error = str(e)[:300]
            if reply:
                break
        if not reply and not error:
            error = "مدل پاسخی نداد."
    except Exception as e:  # noqa: BLE001
        error = str(e)[:300]
    ms = int((time.time() - started) * 1000)
    payload = {"sessionId": session_id, "ms": ms, "provider": provider, "job_id": job_id}
    if reply:
        payload["reply"] = reply
        payload["via"] = via
    else:
        payload["error"] = error or "مدل پاسخی نداد."
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(
                callback_url,
                headers={"Content-Type": "application/json", "x-relay-key": relay_key},
                json=payload,
            )
    except Exception:  # noqa: BLE001
        pass


@app.post("/chat-job")
async def chat_job(body: dict, background_tasks: BackgroundTasks, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    if not body.get("sessionId") or not body.get("provider") or not body.get("model") or not body.get("callback_url"):
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    background_tasks.add_task(_run_chat_job, body)
    return {"ok": True, "accepted": True}


# ---------------------------------------------------------------- image
@app.post("/image")
async def image(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    prompt = body.get("prompt")
    api_key = body.get("api_key")
    model = body.get("model") or "sensenova/sensenova-u1.5-lite"
    if not prompt or not api_key:
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                XKIRO_URL + "/images/generations",
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
                json={"model": model, "prompt": prompt, "n": 1, "size": "1024x1024"},
            )
            if r.status_code != 200:
                return JSONResponse({"ok": False, "error": f"HTTP {r.status_code}", "detail": r.text[:300]}, status_code=502)
            job = r.json()
            job_id = job.get("id") or (job.get("data") or [{}])[0].get("id")
            if not job_id:
                # synchronous response with a URL already
                url = (job.get("data") or [{}])[0].get("url")
                if url:
                    return {"ok": True, "image": url}
                return JSONResponse({"ok": False, "error": "no job id"}, status_code=502)
            # poll the async job (SenseNova takes ~28s)
            deadline = time.time() + 120
            while time.time() < deadline:
                g = await client.get(
                    XKIRO_URL + "/images/generations/" + str(job_id),
                    headers={"Authorization": "Bearer " + api_key},
                )
                if g.status_code == 200:
                    d = g.json()
                    status = d.get("status") or d.get("state")
                    url = (d.get("data") or [{}])[0].get("url") or d.get("url")
                    if url:
                        return {"ok": True, "image": url}
                    if status in ("failed", "error"):
                        return JSONResponse({"ok": False, "error": "image job failed"}, status_code=502)
                await _sleep(3)
            return JSONResponse({"ok": False, "error": "image job timed out"}, status_code=504)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=502)


async def _sleep(seconds: float):
    import asyncio

    await asyncio.sleep(seconds)


# ---------------------------------------------------------------- voice
_whisper_model = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(
            "tiny", download_root="/app/.whisper-cache", device="cpu", compute_type="int8"
        )
    return _whisper_model


@app.post("/voice/transcribe")
async def transcribe(file: UploadFile = File(...), x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    data = await file.read()
    if not data:
        return JSONResponse({"ok": False, "error": "empty audio"}, status_code=400)
    ext = os.path.splitext((file.filename or "audio.ogg"))[1] or ".ogg"
    try:
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in" + ext)
            with open(src, "wb") as f:
                f.write(data)
            wav = os.path.join(d, "in.wav")
            # normalise any voice-note format to 16kHz mono wav
            subprocess.run(
                ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", wav],
                capture_output=True, timeout=60, check=True,
            )
            model = _get_whisper()
            segments, _info = model.transcribe(wav, language="fa")
            text = " ".join(s.text.strip() for s in segments).strip()
        return {"ok": True, "text": text}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)


# ---------------------------------------------------------------- run
# Live code execution for the site's Live Canvas (Titan 2026-11-29).
# POST /run {code, lang, timeout} -> {ok, stdout, stderr, exitCode,
# timedOut}. Python only for now (HTML/JS already runs in the
# browser's sandboxed iframe; other languages come later).
# Sandboxing: subprocess with a hard timeout, a 256 MB memory cap
# (RLIMIT_AS) and a CPU cap, an isolated interpreter (python3 -I),
# a clean environment (no secrets, no PYTHONPATH) and an empty temp
# dir as cwd. Output is capped at 4000 chars so a chatty script
# cannot hang the page. Note: this does NOT unshare the network
# namespace — a script can still reach the internet from the
# container; treat it as a trusted-user runner, not a public judge.
# GUI libraries cannot run on a headless server: they need a display
# (and tkinter's C library is not even installed in the container).
# Detect them early and return a clear message instead of a cryptic
# traceback — a Tk window has nowhere to appear on the server.
GUI_MODULES = ("tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "pygame", "kivy", "turtle")
GUI_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+(" + "|".join(GUI_MODULES) + r")\b", re.M)
# Shown when a GUI program is previewed: the user sees what it looks
# like, but cannot interact with it here — to actually use it they
# must run the code on a desktop (Titan 2026-11-29).
GUI_PREVIEW_MSG = (
    "[این فقط پیش‌نمایش ظاهر برنامه‌ست — اینجا نمی‌توانی با آن کار کنی، فقط می‌توانی ببینی چه شکلی است. "
    "برای اینکه واقعاً کار کند، باید کد را روی دسکتاپ اجرا کنی، "
    "یا دکمه‌ی «ساخت نسخه‌ی وب» را بزن تا هوش مصنوعی همین را به‌صورت HTML بسازد.]"
)
GUI_MSG = (
    "[این کد از کتابخانه‌ی گرافیکی «{lib}» استفاده می‌کند. "
    "اینجا نمی‌توانی از آن استفاده کنی، ولی می‌توانی ظاهر برنامه را ببینی. "
    "برای اینکه واقعاً کار کند، باید کد را روی دسکتاپ اجرا کنی.]"
)


def _run_gui_preview(code: str, workdir: str):
    """Run GUI code under a virtual display and screenshot it.

    Returns (image_b64, stdout, stderr, exit_code). The code runs
    under Xvfb (:99); if it exits within 3s its own output is
    returned (error or a plain script). Otherwise the virtual display
    is screenshotted with scrot, the process is killed, and the PNG
    (base64) is returned — a preview of what the program looks like.
    """
    src = os.path.join(workdir, "main.py")
    with open(src, "w", encoding="utf-8") as f:
        f.write(code)
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONUNBUFFERED": "1", "HOME": workdir, "DISPLAY": ":99"}
    xvfb = None
    proc = None
    try:
        xvfb = subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1024x768x24"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)  # let the virtual display come up
        proc = subprocess.Popen(["python3", "-I", src], cwd=workdir, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=3.0)
            return None, (out or "")[:4000], (err or "")[:4000], proc.returncode
        except subprocess.TimeoutExpired:
            pass
        shot = os.path.join(workdir, "shot.png")
        try:
            subprocess.run(["scrot", shot], env=env, timeout=10, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001
            shot = None
        image_b64 = None
        if shot and os.path.exists(shot):
            with open(shot, "rb") as f:
                raw = f.read()
            if raw:
                image_b64 = base64.b64encode(raw).decode("ascii")
        return image_b64, "", "", None
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        if xvfb is not None:
            try:
                xvfb.terminate()
            except Exception:  # noqa: BLE001
                pass


@app.post("/run")
async def run_code(body: dict, x_relay_key: str | None = Header(default=None)):
    _check_key(x_relay_key)
    code = body.get("code") or ""
    lang = str(body.get("lang") or "python").lower()
    if lang not in ("python", "py"):
        return JSONResponse({"ok": False, "error": "only python is supported for now"}, status_code=400)
    if not code.strip():
        return JSONResponse({"ok": False, "error": "empty code"}, status_code=400)
    if len(code) > 20000:
        return JSONResponse({"ok": False, "error": "code too long (max 20000 chars)"}, status_code=400)
    gui = GUI_IMPORT_RE.search(code)
    if gui:
        lib = gui.group(1)
        try:
            with tempfile.TemporaryDirectory() as d:
                image_b64, out, err, code_ret = _run_gui_preview(code, d)
                if image_b64:
                    return {
                        "ok": True,
                        "stdout": "",
                        "stderr": GUI_PREVIEW_MSG,
                        "image": image_b64,
                        "exitCode": None,
                        "timedOut": False,
                    }
                # No screenshot: the program exited quickly, so return
                # its own output (an error, or a plain script).
                if out or err:
                    return {"ok": True, "stdout": out, "stderr": err, "exitCode": code_ret, "timedOut": False}
                return {"ok": True, "stdout": "", "stderr": GUI_MSG.format(lib=lib), "exitCode": 1, "timedOut": False}
        except Exception:  # noqa: BLE001
            return {"ok": True, "stdout": "", "stderr": GUI_MSG.format(lib=lib), "exitCode": 1, "timedOut": False}
    try:
        timeout = float(body.get("timeout") or 10)
    except Exception:  # noqa: BLE001
        timeout = 10
    timeout = max(1.0, min(timeout, 15.0))

    def _limits():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
        cpu = int(timeout) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))

    try:
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "main.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write(code)
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONUNBUFFERED": "1", "HOME": d}
            r = subprocess.run(
                ["python3", "-I", src],
                cwd=d, env=env, capture_output=True, text=True, timeout=timeout,
                preexec_fn=_limits,
            )
            return {
                "ok": True,
                "stdout": (r.stdout or "")[:4000],
                "stderr": (r.stderr or "")[:4000],
                "exitCode": r.returncode,
                "timedOut": False,
            }
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ""
        err = e.stderr if isinstance(e.stderr, str) else ""
        return {
            "ok": True,
            "stdout": (out or "")[:4000],
            "stderr": ((err or "") + "\n[زمان اجرا تمام شد]").strip()[:4000],
            "exitCode": None,
            "timedOut": True,
        }
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)[:300]}, status_code=500)
