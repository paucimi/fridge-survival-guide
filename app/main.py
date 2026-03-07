"""
The Fridge Survival Guide – Interfaz Web Streamlit
Demo funcional que integra:
  - Módulo de Visión (detección de ingredientes)
  - Motor de Recomendación (recetas con score)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from pathlib import Path

def _download_model_from_gcs():
    model_path = Path("models/yolov8_foodseg.pt")
    if model_path.exists():
        return
    import os
    bucket_name = os.environ.get("GCS_BUCKET", "fridge-models-fridge-survival-guide")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from google.cloud import storage
        client = storage.Client()
        blob = client.bucket(bucket_name).blob("yolov8_foodseg.pt")
        blob.download_to_filename(str(model_path))
        print(f"Modelo descargado de gs://{bucket_name}/yolov8_foodseg.pt")
    except Exception as e:
        print(f"No se pudo descargar modelo de GCS: {e}")

_download_model_from_gcs()

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import logging

# ─────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🧊 The Fridge Survival Guide",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: #e94560; font-size: 2.5rem; margin: 0; }
    .main-header p  { color: #a8b2d8; font-size: 1.1rem; margin-top: 0.5rem; }

    .recipe-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    .recipe-card:hover { border-color: #e94560; transform: translateY(-2px); }
    .score-badge {
        background: #e94560;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    .ingredient-tag {
        display: inline-block;
        background: #2a2a3e;
        border: 1px solid #444;
        padding: 0.15rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 0.15rem;
        color: #cdd6f4;
    }
    .missing-tag { border-color: #f38ba8; color: #f38ba8; }
    .available-tag { border-color: #a6e3a1; color: #a6e3a1; }
    .metric-box {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #313244;
    }
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c23152);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧊 The Fridge Survival Guide</h1>
    <p>Detecta ingredientes en tu frigorífico y descubre qué cocinar con ellos</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CARGA LAZY DE MODELOS (con cache)
# ─────────────────────────────────────────────
def _get_project_root():
    """Encuentra la raíz del proyecto (donde está la carpeta vision/)."""
    import os
    from pathlib import Path
    c = Path(os.path.abspath(__file__)).parent.parent  # app/ → project root
    if (c / "vision").is_dir():
        return c
    # Fallback WSL
    wsl = Path("/mnt/c/Users/pauci/Desktop/fridge_project/fridge_survival_guide")
    if wsl.exists():
        return wsl
    return Path("/home/pauci/fridge_project")

PROJECT_ROOT = _get_project_root()
MODEL_PATH   = str(PROJECT_ROOT / "models" / "efficientnet_best.pt")
RECIPES_PATH = str(PROJECT_ROOT / "data" / "processed" / "recipes_clean.json")


@st.cache_resource(show_spinner="⚙️ Cargando modelos de IA (YOLOv8)...")
def load_detector():
    from vision.detector import FridgeDetector
    import os
    seg_path = str(PROJECT_ROOT / "models" / "yolov8_foodseg.pt")
    return FridgeDetector(
        yoloseg_weights=seg_path if os.path.exists(seg_path) else None,
        efficientnet_weights=MODEL_PATH,
        confidence_threshold=0.35,
    )


@st.cache_resource(show_spinner="🤖 Conectando con Gemini...")
def load_gemini_detector(cloud_function_url: str = ""):
    from recommender.gemini_detector import GeminiDetector
    return GeminiDetector(
        cloud_function_url=cloud_function_url or None,
        model="gemini-2.5-flash",
    )


# ─────────────────────────────────────────────
# VISUALIZACIÓN DE MÁSCARAS DE SEGMENTACIÓN
# ─────────────────────────────────────────────
# Paleta de colores para cada ingrediente detectado
MASK_PALETTE = [
    (233, 69, 96, 140),   # rojo
    (88, 166, 255, 140),  # azul
    (57, 211, 83, 140),   # verde
    (255, 166, 87, 140),  # naranja
    (210, 168, 255, 140), # morado
    (255, 235, 100, 140), # amarillo
    (100, 220, 200, 140), # cyan
    (255, 130, 171, 140), # rosa
]


def overlay_masks(base_image: Image.Image, detections: list) -> Image.Image:
    """
    Superpone máscaras de segmentación coloreadas sobre la imagen original.
    Solo actúa si las detecciones incluyen máscaras (fuente: yoloseg).

    Args:
        base_image: Imagen PIL original (RGB)
        detections: Lista de dicts con 'ingredient', 'confidence', 'mask' (opcional)

    Returns:
        Imagen PIL con máscaras superpuestas y leyenda
    """
    result = base_image.convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    masks_applied = 0
    img_w, img_h = base_image.size

    for i, det in enumerate(detections):
        mask = det.get("mask")
        if mask is None:
            continue

        color = MASK_PALETTE[i % len(MASK_PALETTE)]

        # Redimensionar máscara al tamaño de la imagen si es necesario
        if mask.shape != (img_h, img_w):
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
            mask_img = mask_img.resize((img_w, img_h), Image.NEAREST)
            mask = np.array(mask_img) > 127

        # Crear capa de color para esta máscara
        color_layer = Image.new("RGBA", (img_w, img_h), color[:3] + (0,))
        alpha_mask  = Image.fromarray((mask * color[3]).astype(np.uint8), mode="L")
        color_layer.putalpha(alpha_mask)
        overlay = Image.alpha_composite(overlay, color_layer)
        masks_applied += 1

    if masks_applied == 0:
        return base_image  # sin máscaras, devolver original

    # Componer overlay sobre imagen original
    result = Image.alpha_composite(result, overlay)
    return result.convert("RGB")


@st.cache_resource(show_spinner="📚 Cargando motor de recomendación...")
def load_recommender():
    from recommender.engine import RecipeRecommender
    import os
    recipes_file = RECIPES_PATH if os.path.exists(RECIPES_PATH) else None
    return RecipeRecommender(recipes_file=recipes_file)


# ─────────────────────────────────────────────
# SIDEBAR – Configuración
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuración")

    # ── Modo de detección ─────────────────────────────────────────────────
    detection_mode = st.radio(
        "🔭 Modo de detección",
        options=["🤖 Gemini API (recomendado)", "🎯 YOLOv8-seg Local"],
        help=(
            "Gemini: más preciso, requiere API de Google Cloud.\n"
            "YOLOv8: funciona offline, entrenado con FoodSeg103."
        ),
    )
    use_gemini = detection_mode.startswith("🤖")

    if use_gemini:
        gemini_url = st.text_input(
            "URL Cloud Function (opcional)",
            placeholder="https://REGION-PROJECT.cloudfunctions.net/fridge-detector",
            help=(
                "URL del endpoint de los compañeros. "
                "Si está vacío, usa la API de Gemini directamente con tus credenciales GCP."
            ),
        )
        if not gemini_url:
            import os
            gemini_url = os.environ.get("GEMINI_CLOUD_FUNCTION_URL", "")
    else:
        gemini_url = ""
        confidence_threshold = st.slider(
            "Umbral de confianza (YOLOv8)", 0.1, 0.9, 0.60, 0.05,
            help="Confianza mínima para considerar un ingrediente detectado"
        )

    st.divider()
    top_k = st.slider("Nº de recetas sugeridas", 1, 10, 5)
    min_coverage = st.slider(
        "Cobertura mínima de ingredientes", 0.1, 0.8, 0.25, 0.05,
        help="% mínimo de ingredientes de la receta que debes tener"
    )
    alpha = st.slider(
        "Peso Similitud Semántica", 0.0, 1.0, 0.6, 0.1,
        help="α para score = α·similitud + (1-α)·cobertura"
    )

    st.divider()
    st.markdown("### ℹ️ Sobre el Sistema")
    import os
    seg_model_exists = os.path.exists(str(PROJECT_ROOT / "models" / "yolov8_foodseg.pt"))

    if use_gemini:
        st.success("🤖 Gemini 2.5 Flash activo")
        st.markdown("""
        **Visión:** Gemini 2.5 Flash (multimodal)
        **NLP:** Sentence-BERT (MiniLM-L6)
        **Sinónimos:** Alias bilingüe + expansión semántica SBERT
        **Búsqueda:** FAISS cosine similarity
        """)
    elif seg_model_exists:
        st.success("🎯 YOLOv8-seg (FoodSeg103) activo")
        st.markdown("""
        **Visión:** YOLOv8-seg fine-tuned FoodSeg103
        **NLP:** Sentence-BERT (MiniLM-L6)
        **Búsqueda:** FAISS cosine similarity
        **Dataset:** FoodSeg103 (103 clases, ~7k imgs)
        """)
    else:
        st.warning("⚠️ Usando modelo fallback (EfficientNet)")
        st.markdown("""
        **Visión:** YOLOv8n + EfficientNet-B0 ensemble
        **NLP:** Sentence-BERT (MiniLM-L6)
        **Búsqueda:** FAISS cosine similarity
        """)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📸 Detectar & Recomendar", "🧪 Modo Manual", "📊 Métricas del Sistema"])

with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📸 Sube una foto de tu frigorífico")
        uploaded_file = st.file_uploader(
            "Arrastra o selecciona una imagen",
            type=["jpg", "jpeg", "png", "webp"],
            help="Sube una foto del interior de tu nevera o de los ingredientes sobre la mesa"
        )

        # Imagen de demo si no hay upload
        if not uploaded_file:
            st.info("💡 Sube una imagen o usa el Modo Manual para ingresar ingredientes directamente.")

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

            # Mostrar imagen original o con máscaras si ya hay detecciones
            if "detections" in st.session_state and st.session_state["detections"]:
                has_masks = any(d.get("mask") is not None for d in st.session_state["detections"])
                if has_masks:
                    show_masks = st.toggle("🎭 Mostrar máscaras de segmentación", value=True)
                    if show_masks:
                        masked_img = overlay_masks(image, st.session_state["detections"])
                        st.image(masked_img, caption="Tu foto (con máscaras)", use_container_width=True)
                    else:
                        st.image(image, caption="Tu foto", use_container_width=True)
                else:
                    st.image(image, caption="Tu foto", use_container_width=True)
            else:
                st.image(image, caption="Tu foto", use_container_width=True)

            btn_label = "🤖 Analizar con Gemini" if use_gemini else "🔍 Detectar con YOLOv8"
            if st.button(btn_label, type="primary"):
                with st.spinner("Analizando imagen…"):
                    try:
                        start = time.time()

                        if use_gemini:
                            # ── Modo Gemini ───────────────────────────────
                            gd = load_gemini_detector(gemini_url)
                            if not gd.is_available:
                                st.error(
                                    "Gemini no está configurado. "
                                    "Introduce la URL de la Cloud Function "
                                    "o configura tus credenciales GCP "
                                    "(`gcloud auth application-default login`)."
                                )
                                st.stop()
                            gemini_result = gd.detect(image)
                            detections = gemini_result["raw_detections"]
                            st.session_state["gemini_recipes"] = gemini_result.get(
                                "recetas_gemini", []
                            )
                        else:
                            # ── Modo YOLOv8 ──────────────────────────────
                            detector = load_detector()
                            detector.confidence_threshold = confidence_threshold
                            detections = detector.detect_with_details(image)
                            st.session_state["gemini_recipes"] = []

                        elapsed = time.time() - start
                        st.session_state["detections"] = detections
                        st.session_state["detection_time"] = elapsed
                        st.session_state["uploaded_image"] = image
                        st.rerun()

                    except RuntimeError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Error en detección: {e}")
                        st.info("Tip: Revisa los logs y asegúrate de tener las dependencias instaladas.")

    with col2:
        st.subheader("🥦 Ingredientes Detectados")

        if "detections" in st.session_state and st.session_state["detections"]:
            detections = st.session_state["detections"]
            st.success(f"✅ {len(detections)} ingredientes detectados en {st.session_state['detection_time']:.2f}s")

            # Mostrar chips de ingredientes con confianza
            cols_per_row = 3
            for i in range(0, len(detections), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, det in enumerate(detections[i:i+cols_per_row]):
                    with row_cols[j]:
                        conf_pct = int(det["confidence"] * 100)
                        st.metric(
                            label=det["ingredient"].replace("_", " ").title(),
                            value=f"{conf_pct}%",
                            delta=det.get("source", "model")
                        )

            # Permitir edición manual
            detected_names = [d["ingredient"] for d in detections]
            edited = st.multiselect(
                "✏️ Edita la lista (añade o elimina):",
                options=detected_names + ["egg", "milk", "butter", "rice", "pasta", "onion",
                                          "garlic", "tomato", "chicken", "potato", "carrot"],
                default=detected_names
            )

            # ── Sugerencias rápidas de Gemini ──────────────────────────────
            gemini_recipes = st.session_state.get("gemini_recipes", [])
            if gemini_recipes:
                with st.expander("💡 Gemini sugiere estas recetas (sin score)", expanded=False):
                    for i, r in enumerate(gemini_recipes, 1):
                        st.write(f"{i}. {r}")
                    st.caption(
                        "Estas son las ideas de Gemini. "
                        "Pulsa '🍳 Encontrar Recetas' para obtener las recomendaciones "
                        "con score y detalles del motor semántico."
                    )

            if st.button("🍳 Encontrar Recetas", type="primary"):
                with st.spinner("Buscando recetas compatibles..."):
                    recommender = load_recommender()
                    recommender.alpha = alpha
                    recs = recommender.recommend(edited, top_k=top_k, min_coverage=min_coverage)
                    st.session_state["recommendations"] = recs
                    st.session_state["query_ingredients"] = edited

        elif "detections" in st.session_state:
            st.warning("No se detectaron ingredientes con ese umbral de confianza. Prueba bajarlo en la barra lateral.")


# ─── RECETAS RECOMENDADAS ───────────────────
if "recommendations" in st.session_state:
    st.divider()
    recs = st.session_state["recommendations"]
    query = st.session_state.get("query_ingredients", [])

    st.subheader(f"🍽️ {len(recs)} Recetas Recomendadas para ti")
    st.caption(f"Ingredientes disponibles: {', '.join(query)}")

    if not recs:
        st.warning("No se encontraron recetas con suficiente cobertura. Reduce el umbral mínimo de cobertura.")
    else:
        for i, rec in enumerate(recs):
            with st.container():
                st.markdown(f"""
                <div class="recipe-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h3 style="color:#cdd6f4; margin:0">#{i+1} {rec['name']}</h3>
                        <span class="score-badge">Score: {rec['final_score']:.2f}</span>
                    </div>
                    <div style="margin-top:0.8rem; color:#a6adc8; font-size:0.85rem">
                        ⏱️ {rec['time_minutes']} min &nbsp;|&nbsp; 📊 {rec['difficulty']}
                        &nbsp;|&nbsp; 🎯 Cobertura: {rec['ingredient_coverage']:.0%}
                        &nbsp;|&nbsp; 🔤 Similitud: {rec['semantic_similarity']:.2f}
                    </div>
                    <div style="margin-top:0.8rem">
                        {''.join(f'<span class="ingredient-tag available-tag">✅ {i}</span>' for i in rec['available_ingredients'])}
                        {''.join(f'<span class="ingredient-tag missing-tag">❌ {i}</span>' for i in rec['missing_ingredients'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                with st.expander("Ver instrucciones"):
                    st.write(rec.get("instructions", "Sin instrucciones disponibles."))


# ─────────────────────────────────────────────
# TAB 2: Modo Manual
# ─────────────────────────────────────────────
with tab2:
    st.subheader("🧪 Ingresar Ingredientes Manualmente")
    st.info("Útil para probar el motor de recomendación sin imagen")

    ingredient_input = st.text_input(
        "Escribe ingredientes separados por coma",
        placeholder="ej: tomato, pasta, garlic, basil, olive oil",
    )
    manual_top_k = st.slider("Nº de recetas (manual)", 1, 10, 5, key="manual_k")

    if st.button("🍳 Buscar Recetas", key="manual_search"):
        if ingredient_input.strip():
            ingredients = [i.strip() for i in ingredient_input.split(",") if i.strip()]
            with st.spinner("Buscando..."):
                recommender = load_recommender()
                recommender.alpha = alpha
                recs = recommender.recommend(ingredients, top_k=manual_top_k, min_coverage=0.2)

            if recs:
                st.success(f"✅ {len(recs)} recetas encontradas")
                for i, rec in enumerate(recs):
                    with st.expander(f"#{i+1} {rec['name']} — Score: {rec['final_score']:.2f}"):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Similitud Semántica", f"{rec['semantic_similarity']:.3f}")
                        c2.metric("Cobertura", f"{rec['ingredient_coverage']:.0%}")
                        c3.metric("Score Final", f"{rec['final_score']:.3f}")
                        st.write("**Instrucciones:**", rec.get("instructions", ""))
                        st.write("**Ingredientes faltantes:**", ", ".join(rec["missing_ingredients"]) or "Ninguno 🎉")
            else:
                st.warning("No se encontraron recetas. Prueba con otros ingredientes.")
        else:
            st.error("Introduce al menos un ingrediente.")


# ─────────────────────────────────────────────
# TAB 3: Métricas del Sistema
# ─────────────────────────────────────────────
with tab3:
    st.subheader("📊 Evaluación del Sistema de Recomendación")

    if st.button("🔄 Ejecutar Evaluación con Casos de Prueba"):
        with st.spinner("Evaluando..."):
            from recommender.evaluate import evaluate_recommender
            from recommender.engine import RecipeRecommender as RE

            test_cases = [
                {"ingredients": ["tomato", "pasta", "garlic", "basil"], "expected_recipes": ["Pasta Pomodoro"]},
                {"ingredients": ["egg", "potato", "onion"], "expected_recipes": ["Tortilla Española"]},
                {"ingredients": ["avocado", "tomato", "onion", "lemon"], "expected_recipes": ["Guacamole"]},
                {"ingredients": ["chicken", "rice", "garlic", "ginger"], "expected_recipes": ["Curry de Pollo"]},
                {"ingredients": ["spinach", "egg", "garlic"], "expected_recipes": ["Revuelto de Espinacas y Huevo"]},
            ]
            rec = RE()
            metrics = evaluate_recommender(test_cases, rec)

        st.success("Evaluación completada")
        cols = st.columns(4)
        for i, (metric, value) in enumerate(metrics.items()):
            with cols[i % 4]:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color:#a6adc8; font-size:0.8rem">{metric}</div>
                    <div style="color:#cdd6f4; font-size:1.8rem; font-weight:bold">{value:.3f}</div>
                </div>
                """, unsafe_allow_html=True)
                st.write("")  # espaciado

    st.divider()
    st.markdown("""
    ### Interpretación de Métricas

    | Métrica | Descripción | Target |
    |---------|-------------|--------|
    | **P@1** | ¿La 1ª receta es relevante? | > 0.70 |
    | **P@3** | ¿Las 3 primeras son relevantes? | > 0.60 |
    | **NDCG@5** | Calidad del ranking (posición importa) | > 0.65 |
    | **Coverage** | % del catálogo alguna vez recomendado | > 0.50 |

    ### Análisis de Fallos Conocidos
    - **Sinónimos ES/EN:** "gamba" → "langostino" → resuelto con alias table bilingüe + expansión SBERT
    - **Homónimos:** "pepper" puede ser pimiento o pimienta → resuelto con alias table
    - **Ingredientes compuestos:** "beef broth" no se detecta visualmente → fallback a NLP
    - **Oclusión:** ingredientes tapados → mitigado con RandomErasing en entrenamiento
    - **Iluminación del frigorífico:** ColorJitter en augmentation compensa fondos oscuros
    """)
