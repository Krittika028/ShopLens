FROM python:3.11-slim

# OpenMP runtime used by FAISS
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

# Install dependencies first so Docker can cache this layer
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Code, config, and only the artifacts the API needs
COPY src ./src
COPY configs/default.yaml ./configs/default.yaml
COPY artifacts/encoder_int8_rr_ex1_3.onnx ./artifacts/
COPY artifacts/ft_gallery_emb.npy ./artifacts/
COPY artifacts/gallery_meta.csv ./artifacts/

# Run as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "shoplens.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
