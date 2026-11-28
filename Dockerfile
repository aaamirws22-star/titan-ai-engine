FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_CACHE=/app/.whisper-cache

WORKDIR /app

# System tools: ffmpeg (audio), poppler-utils (pdftotext fallback),
# libreoffice (robust Office -> text conversion).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    poppler-utils \
    libreoffice-writer \
    libreoffice-impress \
    curl \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the Whisper tiny model so the first transcribe call is fast.
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', download_root='/app/.whisper-cache', device='cpu', compute_type='int8')"

COPY app.py .

EXPOSE 8000
# Railway assigns the port via $PORT; fall back to 8000 locally.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
