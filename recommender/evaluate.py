"""
Métricas de Evaluación del Sistema de Recomendación
Métricas estándar de Information Retrieval para Recommender Systems:
  - Precision@K, Recall@K
  - NDCG@K (Normalized Discounted Cumulative Gain)
  - Coverage (diversidad del catálogo recomendado)
  - Hit Rate
"""

import numpy as np
from typing import List, Dict, Optional


def precision_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Precision@K: fracción de recomendaciones relevantes en top-K."""
    recs = recommended[:k]
    hits = sum(1 for r in recs if r in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Recall@K: fracción de ítems relevantes recuperados en top-K."""
    recs = recommended[:k]
    hits = sum(1 for r in recs if r in relevant)
    return hits / len(relevant) if relevant else 0.0


def ndcg_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    NDCG@K: penaliza recomendaciones relevantes que aparecen tarde en la lista.
    Ideal para cuando el orden importa (primer resultado debe ser el mejor).
    """
    dcg = sum(
        1 / np.log2(i + 2)
        for i, rec in enumerate(recommended[:k])
        if rec in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mean_reciprocal_rank(recommended_lists: List[List[str]], relevant_lists: List[List[str]]) -> float:
    """MRR: inverso del rango del primer resultado relevante, promediado."""
    rr_sum = 0.0
    for recs, rels in zip(recommended_lists, relevant_lists):
        for rank, rec in enumerate(recs, 1):
            if rec in rels:
                rr_sum += 1 / rank
                break
    return rr_sum / len(recommended_lists) if recommended_lists else 0.0


def catalog_coverage(all_recommendations: List[List[str]], catalog_size: int) -> float:
    """Coverage: % del catálogo que alguna vez fue recomendado."""
    unique_recs = {r for recs in all_recommendations for r in recs}
    return len(unique_recs) / catalog_size if catalog_size > 0 else 0.0


def evaluate_recommender(
    test_cases: List[Dict],
    recommender,
    k_values: List[int] = [1, 3, 5],
) -> Dict:
    """
    Evaluación completa del recommender.
    
    test_cases: [{"ingredients": [...], "expected_recipes": ["r001", ...]}]
    """
    results = {f"P@{k}": [] for k in k_values}
    results.update({f"R@{k}": [] for k in k_values})
    results.update({f"NDCG@{k}": [] for k in k_values})
    all_recommended_names = []

    for case in test_cases:
        recs = recommender.recommend(case["ingredients"], top_k=max(k_values))
        rec_names = [r["name"] for r in recs]
        all_recommended_names.append(rec_names)
        relevant = case["expected_recipes"]

        for k in k_values:
            results[f"P@{k}"].append(precision_at_k(rec_names, relevant, k))
            results[f"R@{k}"].append(recall_at_k(rec_names, relevant, k))
            results[f"NDCG@{k}"].append(ndcg_at_k(rec_names, relevant, k))

    # Promediar
    summary = {metric: round(np.mean(vals), 4) for metric, vals in results.items()}
    summary["catalog_coverage"] = round(
        catalog_coverage(all_recommended_names, len(recommender.db.recipes)), 4
    )
    return summary


# ─────────────────────────────────────────────
# Script de evaluación rápida
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from recommender.engine import RecipeRecommender

    recommender = RecipeRecommender()

    # Casos de prueba manuales
    test_cases = [
        {
            "ingredients": ["tomato", "pasta", "garlic", "basil"],
            "expected_recipes": ["Pasta Pomodoro"],
        },
        {
            "ingredients": ["egg", "potato", "onion"],
            "expected_recipes": ["Tortilla Española"],
        },
        {
            "ingredients": ["avocado", "tomato", "onion", "lemon"],
            "expected_recipes": ["Guacamole"],
        },
        {
            "ingredients": ["chicken", "rice", "garlic", "ginger"],
            "expected_recipes": ["Curry de Pollo"],
        },
    ]

    metrics = evaluate_recommender(test_cases, recommender)
    print("\n=== Métricas del Sistema de Recomendación ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
