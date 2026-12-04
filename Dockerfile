FROM python:3.12-slim

RUN useradd -m appuser
WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
COPY migrations ./migrations

# CPU-only PyTorch first: the default PyPI wheel bundles CUDA libraries the
# embedding model never uses, which made the image ~10 GB.
RUN pip install --no-cache-dir uv \
    && uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache .

# Bake the embedding model into the image, in a cache the runtime user can
# read (root's default ~/.cache isn't), then forbid runtime downloads so a
# cold start never waits on Hugging Face.
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
ENV HF_HUB_OFFLINE=1

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
