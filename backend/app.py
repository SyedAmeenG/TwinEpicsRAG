import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from search_engine import TwinEpicsSearchEngine, DataNotFoundError
from build_index import build_index

load_dotenv()

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
raw_data_dir = os.environ.get("DATA_DIR", "data")
data_dir = raw_data_dir if os.path.isabs(raw_data_dir) else os.path.join(BASE_DIR, raw_data_dir)
search_engine = None
init_error = None


def _ensure_data_dir(target_dir: str) -> None:
    required_files = ["chunks.parquet", "tfidf_matrix.npz", "tfidf_vectorizer.pkl", "bm25.pkl"]
    if all(os.path.exists(os.path.join(target_dir, f)) for f in required_files):
        return

    for candidate in ("corpus/chunks.json", "corpus/chunks.parquet"):
        corpus_path = os.path.join(BASE_DIR, candidate)
        if os.path.exists(corpus_path):
            print(f"RAG index missing in '{target_dir}'. Generating from '{corpus_path}'...")
            build_index(target_dir, corpus_path)
            return


try:
    _ensure_data_dir(data_dir)
    search_engine = TwinEpicsSearchEngine(data_dir=data_dir)
except DataNotFoundError as e:
    init_error = str(e)
    print(f"STARTUP ERROR: {init_error}")
except Exception as e:
    init_error = str(e)
    print(f"STARTUP ERROR: {init_error}")


def _engine_ready():
    if search_engine is None:
        return False, init_error or "Search engine failed to initialize."
    return True, None


@app.route("/api/query", methods=["POST"])
def query_endpoint():
    ready, err = _engine_ready()
    if not ready:
        return jsonify({"error": err}), 503

    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    k = data.get("k", 15)

    if not query:
        return jsonify({"error": "Empty query provided."}), 400

    if not isinstance(k, int) or k < 1 or k > 50:
        return jsonify({"error": "Parameter 'k' must be an integer between 1 and 50."}), 400

    try:
        results = search_engine.ask_tamil_pro_rag(query, k=k)
        return jsonify(results)
    except Exception as e:
        print(f"Error handling query: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def stats_endpoint():
    ready, err = _engine_ready()
    if not ready:
        return jsonify({"error": err, "ready": False}), 503

    try:
        stats = search_engine.get_stats()
        stats["ready"] = True
        return jsonify(stats)
    except Exception as e:
        return jsonify({"error": str(e), "ready": False}), 500


@app.route("/health", methods=["GET"])
def health():
    ready, err = _engine_ready()
    payload = {
        "status": "healthy" if ready else "degraded",
        "service": "twin-epics-rag-backend",
        "ready": ready,
    }
    if not ready:
        payload["error"] = err
    elif search_engine:
        payload["chunks"] = len(search_engine.chunks_df)
        payload["gemini_configured"] = search_engine.gemini_configured
    return jsonify(payload), 200 if ready else 503


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
