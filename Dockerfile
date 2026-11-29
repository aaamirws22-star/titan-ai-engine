FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_CACHE=/app/.whisper-cache

WORKDIR /app

# System tools: ffmpeg (audio), poppler-utils (pdftotext fallback).
# LibreOffice was removed: it made the Docker build too large/slow
# for the Railway trial plan and the build kept failing. Doc
# extraction for PDF/DOCX/PPTX/TXT works without it.
# xvfb + tk + scrot (Titan 2026-11-29): GUI preview for the Live
# Canvas — tkinter/PyQt code runs under a virtual display (Xvfb) and
# is screenshotted (scrot) so the user sees what the program looks
# like; tk provides the libtk/libtcl runtime the Python tkinter
# module needs (without it, `import tkinter` fails with
# "libtk8.6.so: cannot open shared object file").
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    poppler-utils \
    curl \
    xvfb \
    tk \
    scrot \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8000
# Railway assigns the port via $PORT; fall back to 8000 locally.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
