"""
Motor de Recomendación de Recetas — v2 con soporte Gemini

Mejoras respecto a v1:
  - Aliases bilingüe (español ↔ inglés): "gamba" → "langostino" / "prawn"
  - Expansión semántica per-ingrediente (SBERT + FAISS):
    busca sinónimos en el vocabulario de recetas aunque el nombre no sea exacto
  - Acepta directamente la respuesta de GeminiDetector
  - Score híbrido mejorado con bonus por coincidencias exactas

Flujo:
  detected_ingredients (str list)
    → normalize  (alias table + fuzzy)
    → expand     (SBERT per-ingredient → nearest neighbors en recipe vocab)
    → score      (α·semantic_sim + (1-α)·coverage)
    → top-k
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import faiss
from rapidfuzz import process as rfprocess, fuzz
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# TABLA DE ALIASES BILINGÜE  (español ↔ inglés canónico del corpus)
#
# Estructura: canonical_name → [lista de sinónimos / nombres alternativos]
# El nombre canónico debe coincidir con cómo aparece en las recetas.
# ═══════════════════════════════════════════════════════════════════
INGREDIENT_ALIASES: Dict[str, List[str]] = {
    # ── Proteínas / Marisco ─────────────────────────────────────
    "langostino": [
        "gamba", "gambas", "langostinos", "prawn", "prawns",
        "shrimp", "camarón", "camarones",
    ],
    "salmon": ["salmón", "salmon fillet", "filete de salmón"],
    "tuna":   ["atún", "tuna can", "atún en lata"],
    "cod":    ["bacalao", "merluza", "hake"],
    "chicken": [
        "pollo", "pechuga", "pechuga de pollo",
        "chicken breast", "chicken thigh", "muslo de pollo",
    ],
    "beef":   ["ternera", "carne de res", "carne picada", "minced beef", "ground beef"],
    "pork":   ["cerdo", "carne de cerdo", "lomo"],
    "egg":    ["huevo", "huevos", "eggs"],

    # ── Verduras ────────────────────────────────────────────────
    "tomato":       ["tomate", "tomates", "cherry tomato"],
    "onion":        ["cebolla", "cebollas"],
    "garlic":       ["ajo", "ajos"],
    "potato":       ["patata", "patatas", "papa", "papas"],
    "carrot":       ["zanahoria", "zanahorias"],
    "bell pepper":  [
        "pimiento", "pimiento rojo", "pimiento verde", "pimiento amarillo",
        "pepper", "capsicum", "red pepper", "green pepper", "sweet pepper", "bell_pepper",
    ],
    "lettuce":      ["lechuga"],
    "spinach":      ["espinaca", "espinacas"],
    "broccoli":     ["brócoli", "brocoli"],
    "zucchini":     ["calabacín", "calabacin", "courgette"],
    "eggplant":     ["berenjena", "aubergine"],
    "mushroom":     ["champiñón", "champiñones", "seta", "setas"],
    "cucumber":     ["pepino"],
    "celery":       ["apio"],
    "leek":         ["puerro", "puerros"],
    "asparagus":    ["espárrago", "espárragos"],
    "corn":         ["maíz", "elote", "sweet corn"],
    "peas":         ["guisantes", "arveja"],
    "avocado":      ["aguacate"],

    # ── Lácteos ─────────────────────────────────────────────────
    "cheese":       ["queso", "queso rallado", "parmesano", "parmesan", "mozzarella"],
    "cream":        ["nata", "nata para cocinar", "heavy cream", "crème fraîche"],
    "milk":         ["leche"],
    "butter":       ["mantequilla"],
    "yogurt":       ["yogur", "yoghurt"],

    # ── Cereales / Pasta ────────────────────────────────────────
    "pasta":        ["fideos", "macarrones", "espaguetis", "spaghetti", "penne"],
    "rice":         ["arroz"],
    "bread":        ["pan", "rebanada de pan"],
    "flour":        ["harina"],

    # ── Legumbres ───────────────────────────────────────────────
    "lentils":      ["lentejas"],
    "chickpeas":    ["garbanzos"],
    "beans":        ["alubias", "judías", "frijoles"],

    # ── Condimentos / Otros ─────────────────────────────────────
    "olive oil":    ["aceite", "aceite de oliva", "oil", "vegetable oil", "olive_oil"],
    "lemon":        ["limón", "limon"],
    "lime":         ["lima"],
    "cilantro":     ["cilantro", "coriander"],
    "parsley":      ["perejil"],
    "basil":        ["albahaca"],
    "soy sauce":    ["salsa de soja", "soya sauce", "tamari", "soy_sauce"],
    "ginger":       ["jengibre"],
    "cumin":        ["comino"],
    "paprika":      ["pimentón", "paprika dulce"],
    "spring onion": ["cebolleta", "cebollino", "scallion", "green onion", "spring_onion"],
    "tomato sauce": ["salsa de tomate", "tomate frito", "sofrito"],
}

# ── Índice invertido: alias → nombre canónico ──────────────────────────────
ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canonical, _aliases in INGREDIENT_ALIASES.items():
    ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
    for _alias in _aliases:
        ALIAS_TO_CANONICAL[_alias.lower()] = _canonical


# ═══════════════════════════════════════════════════════════════════
# NORMALIZACIÓN DE INGREDIENTES
# ═══════════════════════════════════════════════════════════════════
def normalize_ingredient(name: str, recipe_vocab: Optional[List[str]] = None) -> str:
    """
    Normaliza un nombre de ingrediente:
      1. Limpieza básica
      2. Lookup exacto en alias table (bilingüe)
      3. Fuzzy matching contra vocabulario de recetas (umbral 78)
    """
    cleaned = re.sub(r"[_\-]+", " ", name.lower()).strip()

    # Lookup exacto
    if cleaned in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[cleaned]

    # Fuzzy matching
    if recipe_vocab:
        result = rfprocess.extractOne(cleaned, recipe_vocab, scorer=fuzz.token_sort_ratio)
        if result and result[1] >= 78:
            return result[0]

    return cleaned


def normalize_ingredients_list(
    detected: List[str], recipe_vocab: Optional[List[str]] = None
) -> List[str]:
    """Normaliza lista eliminando duplicados y manteniendo orden."""
    normalized = [normalize_ingredient(i, recipe_vocab) for i in detected]
    return list(dict.fromkeys(normalized))


# ═══════════════════════════════════════════════════════════════════
# EXPANSIÓN SEMÁNTICA PER-INGREDIENTE
#
# Problema: "gamba" → normaliza a "langostino" (alias table).
# Pero si hay ingredientes sin alias, usamos SBERT para encontrar
# los nombres más cercanos en el vocabulario de recetas.
# ═══════════════════════════════════════════════════════════════════
class SemanticExpander:
    """
    Dado un ingrediente, devuelve los nombres del vocabulario de recetas
    con mayor similitud semántica (SBERT).

    Uso:
      expander = SemanticExpander(encoder, recipe_vocab)
      expansions = expander.expand("gamba", top_k=3, threshold=0.70)
      # → ["langostino", "prawn", "shrimp"]
    """

    def __init__(
        self,
        encoder: SentenceTransformer,
        recipe_vocab: List[str],
        threshold: float = 0.70,
    ):
        self.encoder = encoder
        self.recipe_vocab = recipe_vocab
        self.threshold = threshold
        self._index = None
        self._vocab_embeddings = None
        self._build_index()

    def _build_index(self):
        if not self.recipe_vocab:
            return
        embeddings = self.encoder.encode(
            self.recipe_vocab, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        self._vocab_embeddings = embeddings
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

    def expand(self, ingredient: str, top_k: int = 5) -> List[str]:
        """
        Devuelve hasta top_k ingredientes del vocabulario de recetas
        semánticamente cercanos al ingrediente dado.
        """
        if self._index is None or self._index.ntotal == 0:
            return [ingredient]

        emb = self.encoder.encode(
            [ingredient], normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

        k = min(top_k, self._index.ntotal)
        sims, idxs = self._index.search(emb, k)

        results = []
        for sim, idx in zip(sims[0], idxs[0]):
            if float(sim) >= self.threshold:
                results.append(self.recipe_vocab[idx])

        return results if results else [ingredient]

    def expand_all(
        self, ingredients: List[str], top_k: int = 3
    ) -> List[str]:
        """
        Expande todos los ingredientes y devuelve el conjunto unificado
        (original + sinónimos encontrados), sin duplicados.
        """
        expanded: List[str] = []
        seen = set()

        for ing in ingredients:
            for exp in self.expand(ing, top_k=top_k):
                if exp not in seen:
                    expanded.append(exp)
                    seen.add(exp)

        return expanded


# ═══════════════════════════════════════════════════════════════════
# BASE DE DATOS DE RECETAS
# ═══════════════════════════════════════════════════════════════════
SAMPLE_RECIPES = [
    {
        "id": "r001", "name": "Pasta Pomodoro",
        "ingredients": ["pasta", "tomato", "garlic", "olive oil", "basil"],
        "instructions": "Cocinar pasta al dente. Saltear ajo en aceite, añadir tomate y albahaca.",
        "time_minutes": 25, "difficulty": "easy",
    },
    {
        "id": "r002", "name": "Tortilla Española",
        "ingredients": ["egg", "potato", "onion", "olive oil", "salt"],
        "instructions": "Freír patatas y cebolla. Batir huevos y mezclar. Cuajar a fuego medio.",
        "time_minutes": 35, "difficulty": "medium",
    },
    {
        "id": "r003", "name": "Stir-fry de Verduras",
        "ingredients": ["broccoli", "carrot", "bell pepper", "soy sauce", "garlic", "ginger"],
        "instructions": "Saltear verduras a fuego alto. Añadir salsa de soja y jengibre.",
        "time_minutes": 20, "difficulty": "easy",
    },
    {
        "id": "r004", "name": "Ensalada César",
        "ingredients": ["lettuce", "chicken", "egg", "cheese", "garlic", "olive oil"],
        "instructions": "Preparar aderezo con huevo, ajo y aceite. Mezclar con lechuga y pollo.",
        "time_minutes": 15, "difficulty": "easy",
    },
    {
        "id": "r005", "name": "Sopa de Cebolla",
        "ingredients": ["onion", "butter", "beef", "salt", "cheese", "bread"],
        "instructions": "Caramelizar cebolla en mantequilla. Añadir caldo. Gratinar con queso.",
        "time_minutes": 50, "difficulty": "medium",
    },
    {
        "id": "r006", "name": "Revuelto de Espinacas y Huevo",
        "ingredients": ["egg", "spinach", "garlic", "olive oil", "salt"],
        "instructions": "Saltear espinacas con ajo. Añadir huevos batidos y mezclar suavemente.",
        "time_minutes": 10, "difficulty": "easy",
    },
    {
        "id": "r007", "name": "Curry de Pollo",
        "ingredients": ["chicken", "onion", "garlic", "ginger", "tomato", "cream", "rice"],
        "instructions": "Dorar pollo. Base de cebolla, ajo y jengibre. Añadir especias y crema.",
        "time_minutes": 45, "difficulty": "medium",
    },
    {
        "id": "r008", "name": "Guacamole",
        "ingredients": ["avocado", "tomato", "onion", "lemon", "cilantro", "salt"],
        "instructions": "Machacar aguacate. Mezclar con tomate picado, cebolla, cilantro y limón.",
        "time_minutes": 10, "difficulty": "easy",
    },
    {
        "id": "r009", "name": "Gambas al Ajillo",
        "ingredients": ["langostino", "garlic", "olive oil", "lemon", "parsley"],
        "instructions": "Calentar aceite con ajo. Saltear langostinos 2 min por lado. "
                        "Exprimir limón y añadir perejil.",
        "time_minutes": 15, "difficulty": "easy",
    },
    {
        "id": "r010", "name": "Arroz con Langostinos",
        "ingredients": ["langostino", "rice", "tomato", "onion", "garlic", "olive oil"],
        "instructions": "Sofreír cebolla y ajo. Añadir langostinos y tomate. "
                        "Incorporar arroz y caldo. Cocer 18 min.",
        "time_minutes": 35, "difficulty": "medium",
    },
    {
        "id": "r011", "name": "Pisto Manchego",
        "ingredients": ["zucchini", "bell pepper", "tomato", "onion", "olive oil", "egg"],
        "instructions": "Pochar cebolla y pimiento. Añadir calabacín y tomate. "
                        "Cocer 20 min. Añadir huevo opcional.",
        "time_minutes": 35, "difficulty": "easy",
    },
    {
        "id": "r012", "name": "Crema de Zanahoria",
        "ingredients": ["carrot", "onion", "potato", "cream", "olive oil", "salt"],
        "instructions": "Pochar cebolla. Añadir zanahorias y patata. Caldo hasta cubrir. "
                        "Triturar con nata.",
        "time_minutes": 30, "difficulty": "easy",
    },
]


class RecipeDatabase:
    def __init__(self, recipes_file: Optional[str] = None):
        if recipes_file and Path(recipes_file).exists():
            with open(recipes_file) as f:
                self.recipes = json.load(f)
            logger.info(f"Recetas cargadas desde {recipes_file}: {len(self.recipes)}")
        else:
            self.recipes = SAMPLE_RECIPES
            logger.info(f"Usando recetas de ejemplo ({len(self.recipes)} recetas)")

        # Vocabulario de ingredientes (todos los que aparecen en alguna receta)
        self.recipe_vocab = list({
            ing.lower() for r in self.recipes for ing in r["ingredients"]
        })

    def get_all_ingredients_text(self) -> List[str]:
        return [" ".join(r["ingredients"]) for r in self.recipes]

    def __len__(self):
        return len(self.recipes)


# ═══════════════════════════════════════════════════════════════════
# MOTOR DE RECOMENDACIÓN
# ═══════════════════════════════════════════════════════════════════
class RecipeRecommender:
    """
    Algoritmo híbrido:
      - Normalización de ingredientes (alias table bilingüe + fuzzy)
      - Expansión semántica per-ingrediente (SBERT) para cubrir sinónimos
      - Similitud semántica (SBERT) entre query y recetas
      - Coverage score mejorado usando ingredientes expandidos
      - Score final = α * semantic_sim + (1-α) * coverage

    Compatible con detecciones de:
      - GeminiDetector  (lista de nombres en español/inglés)
      - FridgeDetector  (lista de dicts con 'ingredient', 'confidence')
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        recipes_file: Optional[str] = None,
        alpha: float = 0.6,
        expansion_threshold: float = 0.72,
        expansion_top_k: int = 3,
    ):
        self.alpha = alpha
        self.expansion_threshold = expansion_threshold
        self.expansion_top_k = expansion_top_k

        logger.info(f"Cargando Sentence Transformer: {model_name}")
        self.encoder = SentenceTransformer(model_name)

        self.db = RecipeDatabase(recipes_file)
        self._expander = SemanticExpander(
            self.encoder,
            self.db.recipe_vocab,
            threshold=expansion_threshold,
        )

        self.recipe_embeddings = None
        self._index = None
        self._build_recipe_index()

    # ── Construcción del índice FAISS ──────────────────────────────────────
    def _build_recipe_index(self):
        """Construye índice FAISS sobre el texto de ingredientes de cada receta."""
        texts = self.db.get_all_ingredients_text()
        embeddings = self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        self.recipe_embeddings = embeddings

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)
        logger.info(f"Índice de recetas listo: {len(texts)} recetas (dim={dim})")

    # ── Pipeline de normalización + expansión ──────────────────────────────
    def _prepare_ingredients(self, raw_ingredients: List[str]) -> Tuple[List[str], List[str]]:
        """
        Devuelve (normalized, expanded):
          - normalized: lista tras alias table + fuzzy
          - expanded:   normalized + sinónimos semánticos del vocabulario de recetas
        """
        normalized = normalize_ingredients_list(raw_ingredients, self.db.recipe_vocab)
        expanded = self._expander.expand_all(normalized, top_k=self.expansion_top_k)
        return normalized, expanded

    # ── Coverage mejorado ──────────────────────────────────────────────────
    def _compute_coverage(
        self, expanded_available: List[str], recipe_ingredients: List[str]
    ) -> float:
        """
        Coverage = ingredientes de la receta cubiertos por el query expandido /
                   total ingredientes de la receta.

        Usar el conjunto expandido permite que "gamba" cubra "langostino"
        una vez que ambos ya están en expanded_available.
        """
        avail_set = {i.lower() for i in expanded_available}
        recipe_set = {i.lower() for i in recipe_ingredients}
        if not recipe_set:
            return 0.0
        matched = recipe_set.intersection(avail_set)
        return len(matched) / len(recipe_set)

    # ── Entrada desde GeminiDetector ───────────────────────────────────────
    @staticmethod
    def ingredients_from_gemini(gemini_response: Dict) -> List[str]:
        """
        Extrae la lista de ingredientes desde la respuesta de GeminiDetector.

        Acepta tanto:
          - {"alimentos": [...], "raw_detections": [...], ...}
          - {"raw_detections": [{"ingredient": str, ...}, ...]}
          - ["ingrediente1", "ingrediente2", ...]   (lista directa)
        """
        if isinstance(gemini_response, list):
            return gemini_response

        # Preferir "alimentos" (más limpio), fallback a raw_detections
        alimentos = gemini_response.get("alimentos")
        if alimentos:
            return list(alimentos)

        raw = gemini_response.get("raw_detections", [])
        return [d["ingredient"] for d in raw if d.get("ingredient")]

    # ── Método principal ───────────────────────────────────────────────────
    def recommend(
        self,
        detected_ingredients,
        top_k: int = 5,
        min_coverage: float = 0.25,
    ) -> List[Dict]:
        """
        Recomienda recetas a partir de ingredientes detectados.

        Args:
            detected_ingredients: puede ser:
              - List[str]: nombres de ingredientes (en español o inglés)
              - Dict: respuesta completa de GeminiDetector
              - List[Dict]: lista de dicts {"ingredient": ..., ...} (FridgeDetector)
        """
        # ── Normalizar entrada ────────────────────────────────────────────
        if isinstance(detected_ingredients, dict):
            # Respuesta de GeminiDetector
            raw_list = self.ingredients_from_gemini(detected_ingredients)
        elif detected_ingredients and isinstance(detected_ingredients[0], dict):
            # Lista de dicts de FridgeDetector
            raw_list = [d["ingredient"] for d in detected_ingredients]
        else:
            raw_list = list(detected_ingredients)

        if not raw_list:
            logger.warning("No se recibieron ingredientes.")
            return []

        # ── Normalizar + expandir ─────────────────────────────────────────
        normalized, expanded = self._prepare_ingredients(raw_list)
        logger.info(f"Input raw:       {raw_list}")
        logger.info(f"Normalizado:     {normalized}")
        logger.info(f"Expandido:       {expanded}")

        # ── Embedding del query ───────────────────────────────────────────
        query_text = " ".join(expanded)
        query_emb = self.encoder.encode(
            [query_text], normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

        # ── FAISS top-20 candidatos ───────────────────────────────────────
        k_search = min(20, len(self.db.recipes))
        sims, idxs = self._index.search(query_emb, k_search)

        # ── Score híbrido ─────────────────────────────────────────────────
        results = []
        normalized_set = {n.lower() for n in normalized}
        expanded_set   = {e.lower() for e in expanded}

        for sem_score, idx in zip(sims[0], idxs[0]):
            recipe = self.db.recipes[idx]
            coverage = self._compute_coverage(expanded, recipe["ingredients"])

            if coverage < min_coverage:
                continue

            final_score = self.alpha * float(sem_score) + (1 - self.alpha) * coverage

            # ── Missing / Available desglosados ──────────────────────────
            available = [
                i for i in recipe["ingredients"]
                if i.lower() in expanded_set
            ]
            missing = [
                i for i in recipe["ingredients"]
                if i.lower() not in expanded_set
            ]

            results.append({
                **recipe,
                "semantic_similarity":   round(float(sem_score), 3),
                "ingredient_coverage":   round(coverage, 3),
                "final_score":           round(final_score, 3),
                "available_ingredients": available,
                "missing_ingredients":   missing,
                # extra: qué ingredientes del input se usaron (tras normalizar)
                "matched_from_input":    [n for n in normalized if n.lower() in expanded_set],
            })

        results.sort(key=lambda x: -x["final_score"])
        return results[:top_k]

    # ── Explicación legible ────────────────────────────────────────────────
    def explain(self, recommendation: Dict) -> str:
        lines = [
            f"🍽️ **{recommendation['name']}**",
            f"  Score: {recommendation['final_score']:.2f} "
            f"(semántica: {recommendation['semantic_similarity']:.2f}, "
            f"cobertura: {recommendation['ingredient_coverage']:.0%})",
            f"  ✅ Tienes: {', '.join(recommendation['available_ingredients'])}",
        ]
        if recommendation["missing_ingredients"]:
            lines.append(
                f"  ❌ Falta: {', '.join(recommendation['missing_ingredients'])}"
            )
        lines.append(
            f"  ⏱️ {recommendation['time_minutes']} min | "
            f"📊 {recommendation['difficulty']}"
        )
        return "\n".join(lines)
