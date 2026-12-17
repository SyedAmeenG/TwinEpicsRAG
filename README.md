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

## ☁️ Deployment Guide (Portfolio Production)

To host this project online for free (ideal for resume showcases):

### 1. Deploy the Backend to Hugging Face Spaces (Free 16GB RAM)

Since the dense model `BGE-M3` and `FAISS` require a large memory footprint, standard free hosting tiers (e.g., Render) will crash. Hugging Face Spaces provides a free Docker space with 16GB RAM.

1. Create a free account at [Hugging Face](https://huggingface.co/).
2. Click **New** → **Space**.
3. Fill in details:
   - **Space Name**: `twin-epics-rag-backend`
   - **SDK**: **Docker**
   - **Visibility**: Public
4. In the Space settings, go to **Variables and secrets** and add your `GEMINI_API_KEY` as a **Secret**.
5. Push the contents of the `backend/` folder to the Space Git repository:
   ```bash
   cd backend
   git init
   git remote add origin https://huggingface.co/spaces/<your-username>/twin-epics-rag-backend
   git add app.py search_engine.py build_index.py requirements.txt Dockerfile README.md corpus/
   git commit -m "Deploy Twin Epics RAG backend"
   git push
   ```
   The Dockerfile automatically runs `build_index.py` during the image build, so no manual data upload is needed.
6. Once deployed, note your public URL (e.g., `https://<username>-twin-epics-rag-backend.hf.space`).

### 2. Deploy the Frontend to Netlify

1. Create a `.env.production` file in the frontend folder:
   ```bash
   cd frontend
   echo VITE_API_URL=https://<username>-twin-epics-rag-backend.hf.space > .env.production
   ```
2. Build the production bundle:
   ```bash
   npm install
   npm run build
   ```
3. Deploy to Netlify (choose one method):

   **Option A — Drag and drop:** Log in to [Netlify](https://www.netlify.com/) and drag the `frontend/dist/` folder into the dashboard.

   **Option B — Git-connected site:** Connect your repo, set:
   - Base directory: `frontend`
   - Build command: `npm run build`
   - Publish directory: `frontend/dist`
   - Environment variable: `VITE_API_URL` = your Hugging Face Space URL

4. Netlify will provide a domain (e.g., `https://twin-epics-rag.netlify.app`).

---

## 🎓 Citation

If you use this research or code in your work, please cite the corresponding paper:
```bibtex
@inproceedings{twin_epics_rag2026,
  title={Beyond Similarity: Source-Aware Retrieval for Classical Tamil Twin Epics},
  author={Girisha, Saranya, et al.},
  booktitle={Proceedings of NCVPRIPG},
  year={2026},
  paper_id={277}
}
```
