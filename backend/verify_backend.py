import os
import sys

print("Checking backend files...")

try:
    from search_engine import TwinEpicsSearchEngine, DataNotFoundError
    print("Successfully imported TwinEpicsSearchEngine.")
except Exception as e:
    print(f"Failed to import TwinEpicsSearchEngine: {e}")
    sys.exit(1)

data_dir = os.environ.get("DATA_DIR", "data")

if not os.path.exists(os.path.join(data_dir, "chunks.parquet")):
    print(f"Index not found in '{data_dir}/'. Running build_index.py first...")
    try:
        from build_index import build_index
        script_dir = os.path.dirname(os.path.abspath(__file__))
        corpus_path = os.path.join(script_dir, "corpus", "chunks.json")
        if not os.path.exists(corpus_path):
            corpus_path = os.path.join(script_dir, "corpus", "chunks.parquet")
        build_index(data_dir, corpus_path)
    except Exception as e:
        print(f"Failed to build index: {e}")
        sys.exit(1)

try:
    print("Initializing search engine...")
    engine = TwinEpicsSearchEngine(data_dir=data_dir)
    print("Search engine initialized.")

    print("Running query test...")
    res = engine.ask_tamil_pro_rag("Who burnt Madurai in Silappatikaram?")
    print("Query test complete.")
    print(f"  Intent: {res['intent']}")
    print(f"  Sources: {res['sources']}")
    print(f"  Generation mode: {res['generation_mode']}")
    print(f"  Latency: {res['latency']}s")
    print(f"  Answer preview: {res['answer'][:200]}...")

except Exception as e:
    print(f"Error during search engine verification: {e}")
    sys.exit(1)

print("\nBackend verification successful!")
