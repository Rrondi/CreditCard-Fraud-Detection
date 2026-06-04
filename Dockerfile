FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY web/ web/
COPY wsgi.py run_web.py config.yaml ./

# Trained models — copy outputs/ before build, or mount at runtime
COPY outputs/ outputs/

ENV MODELS_DIR=/app/outputs
ENV SECRET_KEY=change-me-in-production
ENV PORT=8000

EXPOSE 8000

CMD ["gunicorn", "wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "120"]
