FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    CHESSVISION_MODEL_PATH=models/chessvision_model.tflite \
    CHESSVISION_EAGER_LOAD=1 \
    PORT=7860

WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY app.py wsgi.py ./
COPY src/ ./src/
COPY models/ ./models/
COPY samples/ ./samples/
COPY templates/ ./templates/
COPY static/ ./static/

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/healthz', timeout=5)"

CMD ["sh", "-c", "gunicorn wsgi:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120"]
