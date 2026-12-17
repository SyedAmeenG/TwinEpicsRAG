import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    # Paths
    base_dir = r"C:\Users\Syed Ameen\Documents\Girisha\Saranya\twinepics_web_app"
    chunks_path = os.path.join(base_dir, "chunks.parquet")
    embeddings_path = os.path.join(base_dir, "embeddings.npy")
    backup_path = os.path.join(base_dir, "embeddings_bge_m3.npy")

    print("Loading chunks...")
    df = pd.read_parquet(chunks_path)
    print(f"Loaded {len(df)} chunks.")

    # Backup original embeddings if not already done
    if os.path.exists(embeddings_path) and not os.path.exists(backup_path):
        print("Backing up original BGE-M3 embeddings...")
        os.rename(embeddings_path, backup_path)

    print("Loading lightweight model (paraphrase-multilingual-MiniLM-L12-v2)...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    print("Setting up multi-processing pool...")
    pool = model.start_multi_process_pool()

    print("Generating new embeddings using multiple CPU cores...")
    texts = df["text"].tolist()
    embeddings = model.encode_multi_process(texts, pool)
    embeddings = np.array(embeddings, dtype="float32")

    print("Stopping multi-processing pool...")
    model.stop_multi_process_pool(pool)

    print(f"Saving new embeddings to {embeddings_path}...")
    np.save(embeddings_path, embeddings)
    print("Done! Embeddings converted successfully.")

if __name__ == "__main__":
    main()
