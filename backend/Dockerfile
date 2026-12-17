# Use a lightweight python base image
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    WEB_CONCURRENCY=1 \
    PORT=7860 \
    DATA_DIR=data

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py search_engine.py build_index.py ./
COPY corpus/ corpus/
COPY data/ data/

# Build index only if pre-built data files are missing
RUN if [ ! -f data/bm25.pkl ] || [ ! -f data/tfidf_matrix.npz ]; then \
        python build_index.py --data-dir data --corpus corpus/chunks.parquet; \
    fi

EXPOSE 7860

CMD gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120 app:app
