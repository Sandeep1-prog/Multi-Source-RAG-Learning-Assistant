FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for ChromaDB / PyTorch wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY api/ ./api/
COPY public/ ./public/
COPY eval/ ./eval/
COPY streamlit_app.py .

# Optional: pre-cache embedding model at build time for faster cold starts
# RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

ENV PORT=7860
ENV VECTORSTORE_DIR=/app/data/chroma_db
EXPOSE 7860

CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
