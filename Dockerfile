# RAGFlow AI - one image that runs either the API or the Streamlit frontend
# (docker-compose.yml chooses the command).
#
# NOTE: this Dockerfile has not been built in the environment where the project was
# developed (Docker was not installed there). It follows the standard pattern for the
# dependencies in requirements.txt; see README.md -> "Run with Docker".

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

# Run as an ordinary user, not root.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# CPU-only PyTorch first (the default wheel bundles CUDA libraries and is several GB larger).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY --chown=app:app . .
RUN mkdir -p /app/data/uploads /app/data/chroma_db && chown -R app:app /app/data /home/app

USER app
EXPOSE 8000 8501

# Default command: the API. The frontend service overrides it in docker-compose.yml.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
