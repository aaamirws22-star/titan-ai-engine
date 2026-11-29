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
import os
import re
import subprocess
import tempfile
import time

import asyncio
import base64

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, UploadFile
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
    ("coarena", "gemini-3-8-flash"),
    ("xkiro", "qwen/qwen3.8-max:free"),
    ("coarena", "gpt-6-luna"),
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
        # Try the best models in order, up to 60s each.
        ci = 0
        for provider, model in DOC_BG_MODELS:
            if provider == "coarena":
                if not coarena_keys:
                    continue
                api_key = coarena_keys[ci % len(coarena_keys)]
                ci += 1
            else:
                api_key = xkiro_key
            if not api_key:
                continue
            base = XKIRO_URL if provider == "xkiro" else COARENA_URL
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    r = await client.post(
                        base + "/chat/completions",
                        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
                        json={"model": model, "messages": messages, "max_tokens": 8192, "temperature": 0.7},
                    )
                if r.status_code == 200:
                    data = r.json()
                    text = data["choices"][0]["message"]["content"]
                    if text and str(text).strip():
                        reply = str(text)
                        via = model
                        break
            except Exception:  # noqa: BLE001
                continue
        if not reply:
            error = "ساخت سند ناموفق بود."
    except Exception as e:  # noqa: BLE001
        error = str(e)[:300]
    payload = {"sessionId": session_id}
    if reply:
        # Stage 2: formatting — the text is ready. Tell the Worker so
        # the page shows "متن PDF آماده شد، دارم روی فونت و تدوین کار
        # می‌کنم…", then post the finished doc a moment later.
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await client.post(
                    callback_url,
                    headers={"Content-Type": "application/json", "x-relay-key": relay_key},
                    json={"sessionId": session_id, "status": "formatting"},
                )
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(2)
        payload["reply"] = reply
        payload["via"] = via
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
