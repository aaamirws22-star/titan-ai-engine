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

Auth: every endpoint except /health requires the shared relay key in
the `x-relay-key` header. The key is the RELAY_KEY env var (set per
deploy); the Cloudflare Worker stores the same value in KV as
`railway-relay-key` and sends it. Provider API keys (xKiro / CoArena)
are passed per request in the JSON body, never stored here.
"""
import io
import os
import subprocess
import tempfile
import time

import httpx
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

RELAY_KEY = os.environ.get("RELAY_KEY", "")
XKIRO_URL = "https://api.xkiro.com/v1"
COARENA_URL = "https://coarena.ai/api/v1"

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
            # LibreOffice fallback: convert anything Office-like to txt.
            with tempfile.TemporaryDirectory() as d:
                src = os.path.join(d, "in" + os.path.splitext(name)[1])
                with open(src, "wb") as f:
                    f.write(data)
                subprocess.run(
                    ["libreoffice", "--headless", "--convert-to", "txt", "--outdir", d, src],
                    capture_output=True, timeout=60, check=False,
                )
                out = os.path.join(d, "in.txt")
                if os.path.exists(out):
                    text = open(out, encoding="utf-8", errors="ignore").read()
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
    if provider not in ("xkiro", "coarena") or not model or not messages or not api_key:
        return JSONResponse({"ok": False, "error": "bad request"}, status_code=400)
    base = XKIRO_URL if provider == "xkiro" else COARENA_URL
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                base + "/chat/completions",
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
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
