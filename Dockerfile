FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_CACHE=/app/.whisper-cache

WORKDIR /app

# WeasyPrint (Titan 2026-12-03, server-side PDF): fontconfig, Pango/Cairo
# (libpango, libpangocairo, libgdk-pixbuf, libffi, libcairo2,
# shared-mime-info). Persian font: Vazirmatn v33.003 is downloaded at build
# time (pinned release URL) and unpacked into the fonts dir — the package
# fonts-vazirmatn only exists in Debian trixie, and this image is bookworm,
# so apt cannot provide it. fonts-hosny-amiri (Amiri) is installed as well
# so Persian still renders if the Vazirmatn download ever fails.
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
    fontconfig \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libpangocairo-1.0-0 \
    libgdk-pixbuf-2.0-0 \
    libffi-dev \
    libcairo2 \
    shared-mime-info \
    fonts-hosny-amiri \
    unzip \
  && rm -rf /var/lib/apt/lists/*

# Vazirmatn (pinned v33.003) — fails the build loudly if the download
# breaks, so a deploy never silently ships without the Persian font.
RUN mkdir -p /usr/local/share/fonts/vazirmatn \
  && curl -fsSL --retry 3 -o /tmp/vazirmatn.zip \
       "https://github.com/rastikerdar/vazirmatn/releases/download/v33.003/vazirmatn-v33.003.zip" \
  && unzip -j -o /tmp/vazirmatn.zip \
       "fonts/ttf/Vazirmatn-Regular.ttf" \
       "fonts/ttf/Vazirmatn-Medium.ttf" \
       "fonts/ttf/Vazirmatn-SemiBold.ttf" \
       "fonts/ttf/Vazirmatn-Bold.ttf" \
       "fonts/ttf/Vazirmatn-ExtraBold.ttf" \
       -d /usr/local/share/fonts/vazirmatn \
  && rm /tmp/vazirmatn.zip \
  && fc-cache -f

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8000
# Railway assigns the port via $PORT; fall back to 8000 locally.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
