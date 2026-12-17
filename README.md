# Twin Epics Scholar RAG 📖

> **Source-Aware Retrieval-Augmented Generation for Classical Tamil Twin Epics (*Silappatikaram* & *Manimegalai*)**
>
> Award-Winning Presentation (Paper ID 277) at **NCVPRIPG 2026**.

This repository contains the lightweight, interactive web application deployment of the Source-Aware RAG framework. The application allows users to explore cross-context queries, view citation attributions, and analyze RAG performance metrics (latency, search intent, and reranking scores) in real-time through a premium scholarly interface.

---

## 🏛️ Architecture Overview

The system addresses **attribution ambiguity** and **cross-context interference** in historical Tamil epics by using a three-stage routing and retrieval pipeline:

1. **Intent-Based Routing**: Dynamically classifies the search query (using LLM intent or regex keywords) into `Silappatikaram`, `Manimegalai`, or `Both` (Comparative).
2. **Source-Aware Hybrid Search**: Performs combined **FAISS Dense Retrieval (BGE-M3)** and **BM25 Sparse Keyword Search**. If the query targets a single epic, the index isolates that source to suppress cross-source noise.
3. **Cross-Encoder Reranking**: Re-ranks the top results using a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to surface the most relevant context verses.
4. **Scholarly Answer Generation**: Standardizes the retrieved verses into a structured prompt context and generates a grounded response using Google Gemini 2.5 Flash, styled in a Times New Roman academic book layout.

---

## 📂 Project Structure

```
twinepics_web_app/
├── backend/
│   ├── app.py                 # Flask REST API server
│   ├── search_engine.py       # Core routing, search, and reranking engine
│   ├── requirements.txt       # Python dependencies
│   ├── .env.example           # Environment template
│   ├── Dockerfile             # Container configuration for Hugging Face Spaces
│   └── data/                  # [LOCAL ONLY] Place pre-computed Colab assets here
│       ├── chunks.parquet     # Exported text chunks
│       ├── embeddings.npy     # BGE-M3 Dense Embeddings matrix
│       └── bm25.pkl           # Saved sparse index
└── frontend/
    ├── index.html             # Document template
    ├── package.json           # Frontend dependencies
    ├── vite.config.js         # Vite bundler configurations
    └── src/
        ├── main.jsx           # React app entry point
        ├── App.jsx            # Interlocking Search & Diagnostics UI
        └── App.css            # Premium parchment styles
```

---

## 🚀 Local Development Setup

To run the full stack locally:

### 1. Configure the Backend

1. Navigate to the backend folder:
   ```bash
   cd backend
   ```
2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure your API key:
   - Copy `.env.example` to `.env`.
   - Add your `GEMINI_API_KEY`.
5. Build the search index (required once):
   ```bash
   python build_index.py
   ```
   This generates `data/chunks.parquet`, `data/embeddings.npy`, and `data/bm25.pkl` from the curated corpus using BGE-M3 embeddings.
6. Run the server:
   ```bash
   python app.py
   ```

### 2. Configure the Frontend

1. Navigate to the frontend folder:
   ```bash
   cd ../frontend
   ```
2. Install Node dependencies:
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
4. Open your browser to `http://localhost:3000`.

---

