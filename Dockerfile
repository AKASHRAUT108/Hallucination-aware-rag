# ---------- build stage: compile wheels ----------
FROM python:3.10-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- runtime stage ----------
FROM python:3.10-slim
WORKDIR /app

# runtime libs: libgomp1 for FAISS/torch, curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# HF cache baked into image (avoids cold-start downloads)
ENV HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY config/ ./config/
COPY src/ ./src/
COPY app/ ./app/
COPY .env.example ./.env.example


# data: only the eval set is needed at runtime for the demo's example questions
COPY data/eval/ ./data/eval/
COPY data/raw/ ./data/raw/
RUN python -m src.ingestion.build_corpus \
 && python -m src.ingestion.chunker \
 && python -m src.retrieval.vector_store --build
 
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

    # build the FAISS index from raw documents at build time

CMD streamlit run app/demo.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true