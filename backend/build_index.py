"""
Build lightweight RAG index assets from the curated Twin Epics corpus.

Generates (fit for < 512 MB RAM deployments such as Render):
  - data/chunks.parquet
  - data/tfidf_matrix.npz      (float32 char-ngram TF-IDF matrix)
  - data/tfidf_vectorizer.pkl  (fitted TfidfVectorizer)
  - data/bm25.pkl              (compact BM25Okapi sparse index)

Usage:
  python build_index.py [--data-dir data] [--corpus corpus/chunks.json]
"""

import argparse
import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer


def tokenize_tamil(text: str) -> list:
    if not isinstance(text, str):
        return []
    text = re.sub(r"[^\u0B80-\u0BFFa-zA-Z0-9\s]", " ", text)
    return [t for t in text.lower().split() if len(t) > 1]


def load_corpus(corpus_path: str) -> pd.DataFrame:
    if corpus_path.lower().endswith(".parquet"):
        df = pd.read_parquet(corpus_path)
    else:
        with open(corpus_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        df = pd.DataFrame(chunks)

    required = {"id", "epic", "kaathai", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Corpus missing required columns: {missing}")

    df = df.dropna(subset=["text"]).reset_index(drop=True)
    df["epic"] = df["epic"].astype(str).str.strip()
    if "word_count" not in df.columns:
        df["word_count"] = df["text"].astype(str).str.split().str.len().astype("int32")
    if "entities" not in df.columns:
        df["entities"] = "none"
    if "verse_ref" not in df.columns:
        df["verse_ref"] = df.apply(
            lambda r: f"{str(r['epic']).title()} · Kaathai {r['kaathai']}", axis=1
        )
    return df


def build_index(data_dir: str, corpus_path: str, max_features: int = 40000) -> None:
    os.makedirs(data_dir, exist_ok=True)

    print(f"Loading corpus from {corpus_path}...")
    df = load_corpus(corpus_path)
    print(f"  {len(df)} chunks loaded ({df['epic'].value_counts().to_dict()})")

    chunks_path = os.path.join(data_dir, "chunks.parquet")
    tfidf_mat_path = os.path.join(data_dir, "tfidf_matrix.npz")
    tfidf_vec_path = os.path.join(data_dir, "tfidf_vectorizer.pkl")
    bm25_path = os.path.join(data_dir, "bm25.pkl")

    # Remove stale dense embeddings if present from an older build
    stale_emb = os.path.join(data_dir, "embeddings.npy")
    if os.path.exists(stale_emb):
        os.remove(stale_emb)

    texts = df["text"].astype(str).tolist()

    print(f"Fitting char-ngram TF-IDF vectorizer (max_features={max_features}, float32)...")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform(texts).astype(np.float32)

    print("Building compact BM25 sparse index...")
    tokenized_corpus = [tokenize_tamil(doc) for doc in texts]
    bm25_index = BM25Okapi(tokenized_corpus)
    del tokenized_corpus

    # Keep only the columns needed by the search engine to minimize memory
    keep_cols = [c for c in ["id", "epic", "kaathai", "stanza", "text", "word_count", "entities", "verse_ref"] if c in df.columns]
    df[keep_cols].to_parquet(chunks_path, index=False, compression="zstd")

    sp.save_npz(tfidf_mat_path, tfidf_matrix)
    with open(tfidf_vec_path, "wb") as f:
        pickle.dump(vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_index, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved {chunks_path} ({os.path.getsize(chunks_path) / 1024 / 1024:.2f} MB)")
    print(f"Saved {tfidf_mat_path} shape={tfidf_matrix.shape} ({os.path.getsize(tfidf_mat_path) / 1024 / 1024:.2f} MB)")
    print(f"Saved {tfidf_vec_path} ({os.path.getsize(tfidf_vec_path) / 1024 / 1024:.2f} MB)")
    print(f"Saved {bm25_path} ({os.path.getsize(bm25_path) / 1024 / 1024:.2f} MB)")
    print("Index build complete.")


def main():
    parser = argparse.ArgumentParser(description="Build lightweight Twin Epics RAG index")
    parser.add_argument("--data-dir", default="data", help="Output directory for index files")
    parser.add_argument("--corpus", default="corpus/chunks.json", help="Path to corpus JSON or Parquet")
    parser.add_argument("--max-features", type=int, default=40000, help="Max TF-IDF char n-gram features")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isabs(args.corpus):
        corpus_path = args.corpus
    elif os.path.exists(args.corpus):
        corpus_path = os.path.abspath(args.corpus)
    else:
        corpus_path = os.path.join(script_dir, args.corpus)

    if not os.path.exists(corpus_path):
        fallback_parquet = os.path.join(script_dir, "corpus", "chunks.parquet")
        fallback_json = os.path.join(script_dir, "corpus", "chunks.json")
        if os.path.exists(fallback_parquet):
            corpus_path = fallback_parquet
        elif os.path.exists(fallback_json):
            corpus_path = fallback_json
        else:
            print(f"Corpus not found: {corpus_path}", file=sys.stderr)
            sys.exit(1)

    if os.path.isabs(args.data_dir):
        data_dir = args.data_dir
    elif os.path.exists(os.path.dirname(args.data_dir) or ".") and args.data_dir != "data":
        data_dir = os.path.abspath(args.data_dir)
    else:
        data_dir = os.path.join(script_dir, args.data_dir)
    build_index(data_dir, corpus_path, max_features=args.max_features)


if __name__ == "__main__":
    main()
