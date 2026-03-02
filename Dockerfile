# ─────────────────────────────────────────────
# Fridge Survival Guide — Dockerfile
# Imagen: python 3.10 slim para minimizar tamaño
# ─────────────────────────────────────────────
FROM python:3.10-slim

# Metadatos
LABEL maintainer="paucimi@gmail.com"
LABEL description="Fridge Survival Guide — Detección de ingredientes y recomendación de recetas"

# Variables de entorno
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Directorio de trabajo
WORKDIR /app

# Dependencias del sistema (necesarias para opencv y torch)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements primero (aprovecha caché de Docker)
COPY requirements.txt .

# Instalar dependencias Python
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copiar el resto del proyecto
COPY . .

# Crear carpetas necesarias
RUN mkdir -p models logs data/processed data/raw/recipes

# Puerto Streamlit
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Comando de arranque
CMD ["streamlit", "run", "app/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
