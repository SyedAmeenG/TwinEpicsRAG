---
title: Twin Epics RAG Backend
emoji: 📖
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Twin Epics Scholar RAG — Backend API

Flask REST API for source-aware RAG over *Silappatikaram* and *Manimegalai* (8,296 chunks).

## Render / Low-Memory Deployment (512 MB RAM Safe)

1. Root directory: `backend`
2. Build command: `pip install -r requirements.txt && python build_index.py --data-dir data --corpus corpus/chunks.json` (or Docker build automatically generates `data/` from `corpus/chunks.json`, and `app.py` also auto-generates `data/` on startup if missing)
3. Start command: `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120 app:app`
4. Environment variables:
   - `GEMINI_API_KEY` = your Gemini API key
   - `WEB_CONCURRENCY` = `1`

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/api/stats` | Corpus statistics |
| POST | `/api/query` | Run RAG query `{ "query": "...", "k": 15 }` |

## Local Development

```bash
pip install -r requirements.txt
python build_index.py --data-dir data --corpus corpus/chunks.json
python app.py
```
