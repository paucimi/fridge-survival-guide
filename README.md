# 🧊 The Fridge Survival Guide

### Computer Vision (Segmentación) + Recommender Systems · YOLOv8-seg + FoodSeg103

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/model-YOLOv8n--seg-green.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-red.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/deploy-Docker-blue.svg)](https://www.docker.com/)

---

## ¿Qué hace este sistema?

Subes una foto de tu frigorífico → el sistema detecta los ingredientes con **YOLOv8n-seg fine-tuned en FoodSeg103** (segmentación a nivel de píxel) → y recomienda recetas usando **Sentence-BERT + FAISS**.

```
📷 Foto del fridge
       ↓
🔍 YOLOv8n-seg (FoodSeg103, 57 clases)  →  ["tomato", "pasta", "garlic"]
       │                                      + máscara píxel por ingrediente
       ↓
🧠 Sentence-BERT (all-MiniLM-L6-v2)    →  vector 384-dim
       ↓
⚡ FAISS cosine search                  →  top-20 recetas candidatas
       ↓
📐 Score híbrido                        →  0.6 × similitud + 0.4 × cobertura
       ↓
🍽️ "Pasta Pomodoro" (0.87), "Bruschetta" (0.71)...
```

### Resultados del modelo de visión

| Modelo | Dataset | Métrica | Valor |
|--------|---------|---------|-------|
| EfficientNet-B0 (baseline) | Food-101 | F1-macro | 0.24 |
| **YOLOv8n-seg (fine-tuned)** | **FoodSeg103** | **mAP50** | **0.30** (+26%) |

---

## Estructura del Repositorio

```
fridge_survival_guide/
│
├── 📁 vision/
│   ├── detector.py          # YOLOv8n-seg inference + fallback stack
│   ├── foodseg_classes.py   # 57 clases FoodSeg103 → ingredientes
│   └── train.py             # (legacy EfficientNet-B0)
│
├── 📁 recommender/
│   ├── engine.py            # Sentence-BERT + FAISS
│   └── evaluate.py          # P@K, NDCG@K, Coverage
│
├── 📁 app/
│   └── main.py              # Interfaz Streamlit con overlay de máscaras
│
├── 📁 data/
│   ├── prepare_foodseg103.py  # Conversión FoodSeg103 → YOLO-seg polígonos
│   └── prepare.py             # (legacy)
│
├── 📁 notebooks/
│   ├── 00_descarga_datasets.ipynb
│   ├── 01_EDA.ipynb
│   ├── 02_preprocesado.ipynb
│   ├── 03_entrenamiento.ipynb
│   └── 04_foodseg103_training.ipynb  # Pipeline completo YOLOv8-seg
│
├── 📁 models/
│   └── yolov8_foodseg.pt    # Pesos fine-tuned (no incluido en repo, ver abajo)
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🐳 Opción A — Docker 

La forma más rápida de ejecutar la app sin instalar nada:

```bash
# 1. Clona el repositorio
git clone https://github.com/paucimi/fridge-survival-guide.git
cd fridge-survival-guide

# 2. Descarga el modelo entrenado (ver sección "Modelo")
# y colócalo en: models/yolov8_foodseg.pt

# 3. Lanza con Docker Compose
docker-compose up --build
```

Abre tu navegador en: **http://localhost:8501**

> El contenedor monta `./models` y `./data/processed` como volúmenes —
> no necesitas reconstruir la imagen al cambiar el modelo.

---

## 🛠️ Opción B — Instalación manual

### Requisitos

- Python 3.10+
- `pip` actualizado
- ~4 GB de RAM

### Pasos

```bash
# 1. Clonar
git clone https://github.com/paucimi/fridge-survival-guide.git
cd fridge-survival-guide

# 2. Entorno virtual
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Lanzar la app
streamlit run app/main.py
```

---

## 🤖 Modelo entrenado

El modelo (`models/yolov8_foodseg.pt`) **no se incluye en el repositorio** por tamaño.

Para obtenerlo tienes dos opciones:

**A) Entrenarlo tú mismo** (requiere FoodSeg103 y ~1h en GPU):

```bash
# 1. Descarga FoodSeg103 desde Kaggle:
#    https://www.kaggle.com/datasets/...
#    Extrae en: data/raw/FoodSeg103/

# 2. Convierte máscaras a formato YOLO-seg
python data/prepare_foodseg103.py \
    --foodseg_dir data/raw/FoodSeg103 \
    --output_dir data/yolo_foodseg

# 3. Entrena
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n-seg.pt')
model.train(
    data='data/yolo_foodseg/dataset.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    project='models/runs',
    name='foodseg103'
)
"
# El mejor modelo queda en: models/runs/foodseg103/weights/best.pt
# Cópialo a: models/yolov8_foodseg.pt
```

**B) Usar el pipeline de notebooks** (recomendado, paso a paso):

```bash
jupyter notebook notebooks/04_foodseg103_training.ipynb
```

---

## 📓 Notebooks

Los notebooks están ordenados como pipeline secuencial:

| Nº | Notebook | Contenido |
|----|----------|-----------|
| 00 | `00_descarga_datasets.ipynb` | Verifica FoodSeg103, genera recipes_clean.json |
| 01 | `01_EDA.ipynb` | Análisis de clases, distribución, co-ocurrencias |
| 02 | `02_preprocesado.ipynb` | Conversión PNG → YOLO-seg polígonos |
| 03 | `03_entrenamiento.ipynb` | Histórico EfficientNet-B0, comparativa |
| 04 | `04_foodseg103_training.ipynb` | Pipeline completo YOLOv8n-seg fine-tuning |

---

## 🖥️ Uso de la Aplicación

```
1. Tab "📸 Detectar & Recomendar"
   → Sube una foto de tu nevera (JPG, PNG, WEBP)
   → Clic en "🔍 Detectar Ingredientes"
   → Activa "Mostrar máscaras de segmentación" para ver el overlay
   → Revisa y edita la lista detectada si hace falta
   → Clic en "🍳 Encontrar Recetas"
   → Las recetas aparecen ordenadas por score

2. Tab "🧪 Modo Manual"
   → Escribe: tomato, pasta, garlic, basil
   → Útil para probar sin necesitar foto

3. Tab "📊 Métricas del Sistema"
   → Clic "🔄 Ejecutar Evaluación"
   → Ve P@K, NDCG@K y Coverage
```

**Barra lateral:**
- Umbral de confianza: confianza mínima para detectar un ingrediente
- Nº de recetas: cuántas sugerencias mostrar
- Cobertura mínima: % de ingredientes de la receta que tienes
- Peso semántico α: balance entre similitud NLP y cobertura

Si el modelo YOLOv8-seg está disponible la app muestra:
> ✅ YOLOv8-seg (FoodSeg103) activo

Si no, hace fallback a YOLOv8 genérico o EfficientNet-B0.

---

## ☁️ Despliegue en Google Cloud

```
VM recomendada:
  Tipo de máquina:   e2-standard-4  (4 vCPU, 16 GB RAM)
  Disco:             50 GB SSD
  SO:                Ubuntu 22.04 LTS
```

```bash
# En la VM, con Docker instalado:
git clone https://github.com/paucimi/fridge-survival-guide.git
cd fridge-survival-guide

# Sube el modelo
gcloud compute scp models/yolov8_foodseg.pt NOMBRE_VM:~/fridge-survival-guide/models/

# Abre el puerto 8501
gcloud compute firewall-rules create allow-streamlit \
    --allow=tcp:8501 \
    --direction=INGRESS \
    --source-ranges=0.0.0.0/0

# Lanza
docker-compose up --build -d
```

| Escenario | VM | Tiempo | Coste aprox. |
|-----------|----|----|------|
| Demo rápida (Docker) | e2-standard-4 | 2h | ~$0.26 |
| Entrenamiento completo | e2-standard-4 + GPU | 3h | ~$0.90 |

> Recuerda **detener la VM** cuando no la uses para no generar costes.

---

## 🔧 Solución de Problemas

**`ModuleNotFoundError: No module named 'vision'`**
```bash
cd ~/fridge-survival-guide
source .venv/bin/activate
streamlit run app/main.py
```

**`FileNotFoundError: models/yolov8_foodseg.pt`**
```bash
# El modelo no está incluido en el repo. Ver sección "Modelo entrenado".
# La app hace fallback automático a YOLOv8 genérico si no lo encuentra.
```

**`OSError: [Errno 98] Address already in use`**
```bash
pkill -f streamlit
streamlit run app/main.py
```

**La app se corta al cerrar la terminal SSH**
```bash
nohup docker-compose up > logs/app.log 2>&1 &
tail -f logs/app.log
```

---

## 🗂️ Stack Tecnológico

| Componente | Tecnología |
|------------|-----------|
| Segmentación | YOLOv8n-seg (Ultralytics), fine-tuned en FoodSeg103 |
| Dataset | FoodSeg103 — 7.000 imgs, 103 clases, máscaras PNG |
| Preprocesado | cv2.findContours + approxPolyDP → polígonos YOLO-seg |
| Recomendación | Sentence-BERT (all-MiniLM-L6-v2) + FAISS cosine |
| Frontend | Streamlit 1.28+ con overlay de máscaras |
| Despliegue | Docker + Docker Compose |
| Código | Python 3.10, PyTorch, OpenCV |

---

## 👩‍💻 Autora

**Paola León** ·
[github.com/paucimi](https://github.com/paucimi)
