"""
Integración con Gemini API para detección de ingredientes.

Soporta dos modos de uso:
  1. Cloud Function (URL del endpoint HTTP de los compañeros)
  2. Directo vía google-genai SDK (como el código de los compañeros, sin Cloud Function)

Formato de respuesta esperado (igual que la Cloud Function de los compañeros):
  {
    "alimentos": ["tomate", "cebolla", "gambas", ...],
    "recetas": ["Receta 1", "Receta 2", ...]
  }
"""

import base64
import json
import logging
import os
import re
from io import BytesIO
from typing import Dict, List, Optional

import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# PROMPT — mismo estilo que el de los compañeros pero más específico
# para devolver ingredientes individuales (no platos)
# ─────────────────────────────────────────────────────────────────
GEMINI_PROMPT = """Analiza esta imagen de nevera o de ingredientes sobre la mesa.

Devuelve SOLO un JSON válido con este formato exacto:
{
  "alimentos": ["ingrediente1", "ingrediente2", ...],
  "recetas": ["nombre receta 1", "nombre receta 2", "nombre receta 3", "nombre receta 4", "nombre receta 5"]
}

Instrucciones:
- "alimentos": ingredientes INDIVIDUALES visibles (ej: "langostinos", "tomate", "huevo"). No pongas platos.
- Sé específico: "langostinos" en lugar de "marisco", "pechuga de pollo" en lugar de "carne".
- "recetas": 5 recetas que se puedan hacer con esos ingredientes (solo el nombre).
- Sin texto adicional fuera del JSON.
"""


class GeminiDetector:
    """
    Detecta ingredientes en imágenes usando Gemini 2.5 Flash.

    Modos de uso:

    A) Vía Cloud Function de los compañeros (recomendado en producción):
       >>> detector = GeminiDetector(cloud_function_url="https://REGION-PROJECT.cloudfunctions.net/fridge-detector")

    B) Vía API directa con credenciales GCP (mismo código que los compañeros):
       >>> detector = GeminiDetector()
       # Requiere: gcloud auth application-default login  o  GOOGLE_APPLICATION_CREDENTIALS

    C) Vía variable de entorno:
       export GEMINI_CLOUD_FUNCTION_URL="https://..."
       >>> detector = GeminiDetector()
    """

    def __init__(
        self,
        cloud_function_url: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        timeout: int = 30,
    ):
        self.cloud_function_url = cloud_function_url or os.environ.get(
            "GEMINI_CLOUD_FUNCTION_URL"
        )
        self.model = model
        self.timeout = timeout
        self._client = None

        # Solo inicializar cliente directo si no hay Cloud Function configurada
        if not self.cloud_function_url:
            self._init_direct_client()

    # ── Inicialización del cliente directo ──────────────────────────────────
    def _init_direct_client(self):
        """
        Inicializa cliente Gemini directo usando google-genai + Vertex AI.
        Exactamente igual que el código de los compañeros.
        """
        try:
            from google import genai
            import google.auth

            credentials, project_id = google.auth.default()
            location = os.environ.get("VERTEX_AI_LOCATION", "europe-west1")

            self._client = genai.Client(
                vertexai=True,
                project=project_id,
                location=location,
                credentials=credentials,
            )
            logger.info(
                f"Cliente Gemini directo listo "
                f"(project={project_id}, location={location}, model={self.model})"
            )
        except Exception as exc:
            logger.warning(f"No se pudo inicializar cliente Gemini directo: {exc}")
            logger.warning(
                "Opciones: configura GEMINI_CLOUD_FUNCTION_URL "
                "o ejecuta 'gcloud auth application-default login'"
            )

    # ── API pública ──────────────────────────────────────────────────────────
    def detect(self, image: Image.Image) -> Dict:
        """
        Analiza una imagen y detecta ingredientes.

        Returns:
            {
                "alimentos": ["tomate", "cebolla", ...],         # ingredientes raw de Gemini
                "recetas_gemini": ["Ensalada...", ...],          # sugerencias de Gemini
                "raw_detections": [                              # formato compatible con FridgeDetector
                    {"ingredient": str, "confidence": float, "source": "gemini", "mask": None},
                    ...
                ]
            }
        """
        if self.cloud_function_url:
            return self._detect_via_cloud_function(image)
        elif self._client:
            return self._detect_via_direct_api(image)
        else:
            raise RuntimeError(
                "Gemini no está configurado.\n"
                "Opciones:\n"
                "  1. Variable de entorno: GEMINI_CLOUD_FUNCTION_URL=https://...\n"
                "  2. Credenciales GCP: gcloud auth application-default login"
            )

    @property
    def is_available(self) -> bool:
        """True si Gemini está configurado y disponible."""
        return bool(self.cloud_function_url or self._client)

    # ── Modo 1: Cloud Function de los compañeros ────────────────────────────
    def _detect_via_cloud_function(self, image: Image.Image) -> Dict:
        """
        Llama al endpoint HTTP de los compañeros.
        Mismo contrato que su Cloud Function: envía image_base64, recibe JSON.
        """
        b64 = self._image_to_base64(image)

        try:
            resp = requests.post(
                self.cloud_function_url,
                json={"image_base64": b64},
                timeout=self.timeout,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            logger.info(
                f"Cloud Function respondió: {len(data.get('alimentos', []))} alimentos"
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Timeout llamando Cloud Function ({self.timeout}s). "
                "¿Está desplegada la función?"
            )
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"No se pudo conectar con la Cloud Function: {self.cloud_function_url}"
            )
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Error en Cloud Function: {exc}")

        return self._parse_response(data)

    # ── Modo 2: API directa (mismo código que los compañeros) ───────────────
    def _detect_via_direct_api(self, image: Image.Image) -> Dict:
        """
        Llama directamente a Gemini via google-genai SDK.
        Código equivalente al hello_http() de los compañeros.
        """
        from google.genai import types

        b64 = self._image_to_base64(image)
        image_part = types.Part.from_bytes(
            data=base64.b64decode(b64),
            mime_type="image/jpeg",
        )

        response = self._client.models.generate_content(
            model=self.model,
            contents=[GEMINI_PROMPT, image_part],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        # Parsear respuesta JSON (con fallback regex por si Gemini añade texto extra)
        try:
            data = json.loads(response.text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response.text, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                raise RuntimeError(
                    f"Gemini no devolvió JSON válido: {response.text[:300]}"
                )

        logger.info(
            f"Gemini API respondió: {len(data.get('alimentos', []))} alimentos"
        )
        return self._parse_response(data)

    # ── Helpers ─────────────────────────────────────────────────────────────
    @staticmethod
    def _image_to_base64(image: Image.Image) -> str:
        """Convierte imagen PIL a base64 JPEG (máx 1200px para optimizar tokens)."""
        # Redimensionar si es muy grande (reduce coste de tokens)
        max_side = 1200
        if max(image.size) > max_side:
            image = image.copy()
            image.thumbnail((max_side, max_side), Image.LANCZOS)

        buf = BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @staticmethod
    def _parse_response(data: Dict) -> Dict:
        """
        Convierte la respuesta Gemini al formato interno del proyecto.

        Entrada (formato Cloud Function de los compañeros):
          {"alimentos": ["tomate", ...], "recetas": ["Ensalada...", ...]}

        Salida (compatible con FridgeDetector y RecipeRecommender):
          {
            "alimentos": [...],
            "recetas_gemini": [...],
            "raw_detections": [{"ingredient": str, "confidence": float, "source": "gemini", "mask": None}]
          }
        """
        alimentos = [
            ing.lower().strip()
            for ing in data.get("alimentos", [])
            if ing.strip()
        ]
        recetas_gemini = data.get("recetas", [])

        raw_detections = [
            {
                "ingredient": ing,
                "confidence": 1.0,  # Gemini no da score por ingrediente
                "source": "gemini",
                "mask": None,
            }
            for ing in alimentos
        ]

        return {
            "alimentos": alimentos,
            "recetas_gemini": recetas_gemini,
            "raw_detections": raw_detections,
        }
