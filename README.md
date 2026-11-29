# titan-ai-engine (Railway)

Heavy-processing engine for Titan's AI site + Telegram bot. Runs on
Railway because Netlify Functions are capped at 10s and are Node.js
only; this service has no timeout problem and has real system tools
(ffmpeg, LibreOffice, poppler, Whisper).

## Endpoints (all except /health need `x-relay-key: <RELAY_KEY>`)

| Method | Path | What it does |
|---|---|---|
| GET | /health | `{"ok": true}` |
| POST | /extract | multipart file (pdf/docx/pptx/txt) → `{"ok": true, "text": ..., "chars": N}` |
| POST | /chat | `{provider: xkiro\|coarena, model, messages, max_tokens, api_key}` → `{"ok": true, "reply": ...}` (60s timeout, no 5s cap) |
| POST | /doc | background doc generation: `{sessionId, prompt, system, history, attachment?, xkiro_key, coarena_keys, callback_url, relay_key}` → `{"ok": true, "accepted": true}` immediately; the doc is generated in a BackgroundTask (best models, 60s each) and POSTed to `callback_url` (the Worker's `/api/doc-result`) with `x-relay-key` |
| POST | /chat-job | background single-model chat: `{sessionId, provider, model, messages, max_tokens, api_key?, coarena_keys?, callback_url, relay_key}` → `{"ok": true, "accepted": true}` immediately; one provider+model, 150s timeout (CoArena tries up to 2 keys), result POSTed to `callback_url` (the Worker's `/api/chat-result`) with `x-relay-key` — used for the user's selected model so a heavy answer never hits the Worker's ~28s request budget |
| POST | /image | `{prompt, api_key, model?}` → SenseNova async job, polled here → `{"ok": true, "image": url}` |
| POST | /voice/transcribe | multipart audio → faster-whisper tiny (fa) → `{"ok": true, "text": ...}` |
| POST | /run | sandboxed Python: `{code, lang: "python", timeout?}` → `{"ok": true, "stdout": ..., "stderr": ..., "exitCode": N, "timedOut": bool}` (10s default, max 15s; 256 MB cap; clean env; empty temp dir) |

Provider API keys (xKiro / CoArena) are passed per request in the
JSON body and are never stored on Railway. The relay key is the
`RELAY_KEY` env var; the Cloudflare Worker stores the same value in
KV as `railway-relay-key`.

## Deploy (via Railway API, token in the Secure Vault)

1. Create a Railway project + service from this folder (Dockerfile).
2. Set env var `RELAY_KEY` to a fresh random value; store the same
   value in the Worker's KV as `railway-relay-key`.
3. Generate a public domain for the service
   (`https://<service>-production.up.railway.app`).
4. The Worker calls it for /extract, /chat (slow models), /image,
   /voice/transcribe and /run (sandboxed Python), falling back to
   Netlify/direct when it is down.

## Local test

```
pip install -r requirements.txt
RELAY_KEY=test uvicorn app:app --port 8000
curl localhost:8000/health
```
