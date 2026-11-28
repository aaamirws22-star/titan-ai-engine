FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_CACHE=/app/.whisper-cache

WORKDIR /app

# System tools: ffmpeg (audio), poppler-utils (pdftotext fallback).
# LibreOffice was removed: it made the Docker build too large/slow
# for the Railway trial plan and the build kept failing. Doc
# extraction for PDF/DOCX/PPTX/TXT works without it.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    poppler-utils \
    curl \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8000
# Railway assigns the port via $PORT; fall back to 8000 locally.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
