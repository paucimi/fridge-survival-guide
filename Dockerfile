FROM python:3.10-slim
LABEL maintainer="paucimi@gmail.com"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev curl git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app/         ./app/
COPY vision/      ./vision/
COPY recommender/ ./recommender/
RUN mkdir -p data/processed data/raw/recipes

RUN mkdir -p models logs data/processed data/raw/recipes

# Verificación en build time
RUN echo "✅ Verificando archivos:" && ls -la /app/app/main.py && ls -la /app/recommender/engine.py

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:${PORT}/_stcore/health || exit 1

CMD ["streamlit", "run", "/app/app/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
