"""
Mapping de las 103 clases de FoodSeg103 a nombres de ingredientes
normalizados compatibles con el motor de recomendación.

FoodSeg103 (LARC-CMU-MML/FoodSeg103):
  - 103 categorías de alimentos con segmentación semántica píxel a píxel
  - ~7.118 imágenes de entrenamiento, ~2.135 de test
  - Máscaras PNG: valor de píxel = class_id (0=fondo, 1-103=alimento)

Referencia: Wu et al. (2021) "A Large-Scale Benchmark for Food Image Segmentation"
"""

# ─────────────────────────────────────────────────────────────────
# CLASES FOODSEG103 (id → nombre oficial del dataset)
# Orden exacto según category.txt del dataset original
# ─────────────────────────────────────────────────────────────────
FOODSEG103_CATEGORY = {
    0:  "background",
    1:  "candy",
    2:  "egg tart",
    3:  "french fries",
    4:  "chocolate",
    5:  "biscuit",
    6:  "popcorn",
    7:  "pudding",
    8:  "ice cream",
    9:  "cheese butter",
    10: "cake",
    11: "wine",
    12: "milkshake",
    13: "coffee",
    14: "juice",
    15: "milk",
    16: "tea",
    17: "almond",
    18: "red beans",
    19: "cashew",
    20: "dried cranberries",
    21: "soy",
    22: "walnut",
    23: "peanut",
    24: "egg",
    25: "apple",
    26: "date",
    27: "apricot",
    28: "avocado",
    29: "banana",
    30: "strawberry",
    31: "cherry",
    32: "blueberry",
    33: "raspberry",
    34: "mango",
    35: "olives",
    36: "peach",
    37: "lemon",
    38: "pear",
    39: "fig",
    40: "pineapple",
    41: "grape",
    42: "kiwi",
    43: "melon",
    44: "orange",
    45: "watermelon",
    46: "steak",
    47: "pork",
    48: "chicken duck",
    49: "sausage",
    50: "fried meat",
    51: "lamb",
    52: "sauce",
    53: "crab",
    54: "fish",
    55: "shellfish",
    56: "shrimp",
    57: "soup",
    58: "bread",
    59: "corn",
    60: "hamburg",
    61: "pizza",
    62: "hanamaki baozi",
    63: "wonton dumplings",
    64: "pasta",
    65: "noodles",
    66: "rice",
    67: "pie",
    68: "tofu",
    69: "eggplant",
    70: "potato",
    71: "garlic",
    72: "cauliflower",
    73: "tomato",
    74: "kelp",
    75: "seaweed",
    76: "spring onion",
    77: "rape",
    78: "ginger",
    79: "okra",
    80: "lettuce",
    81: "pumpkin",
    82: "cucumber",
    83: "white radish",
    84: "carrot",
    85: "asparagus",
    86: "bamboo shoots",
    87: "broccoli",
    88: "celery stick",
    89: "cilantro mint",
    90: "snow peas",
    91: "cabbage",
    92: "bean sprouts",
    93: "onion",
    94: "pepper",
    95: "green beans",
    96: "French beans",
    97: "king oyster mushroom",
    98: "shiitake",
    99: "enoki mushroom",
    100: "oyster mushroom",
    101: "white button mushroom",
    102: "salad",
    103: "other ingredients",
}

# ─────────────────────────────────────────────────────────────────
# MAPPING FoodSeg103 → nombre normalizado para el recommender
# Solo incluye clases relevantes para una nevera doméstica
# Clases omitidas: candy, popcorn, pudding, milkshake, etc.
# ─────────────────────────────────────────────────────────────────
FOODSEG_TO_INGREDIENT = {
    # Lácteos y huevos
    9:  "butter",      # cheese butter → butter (más común en nevera)
    15: "milk",
    24: "egg",

    # Frutas
    25: "apple",
    28: "avocado",
    29: "banana",
    30: "strawberry",
    31: "cherry",
    34: "mango",
    35: "olives",
    37: "lemon",
    38: "pear",
    40: "pineapple",
    41: "grapes",
    42: "kiwi",
    44: "orange",
    45: "watermelon",

    # Carnes y proteínas
    46: "beef",        # steak
    47: "pork",
    48: "chicken",     # chicken duck → chicken
    49: "sausage",
    51: "lamb",
    53: "crab",
    54: "fish",
    56: "shrimp",

    # Panadería y cereales
    58: "bread",
    59: "corn",
    64: "pasta",
    65: "pasta",       # noodles → pasta (similar en recetas)
    66: "rice",
    68: "tofu",

    # Verduras
    69: "eggplant",
    70: "potato",
    71: "garlic",
    72: "cauliflower",
    73: "tomato",
    76: "spring_onion",
    78: "ginger",
    80: "lettuce",
    81: "pumpkin",
    82: "cucumber",
    84: "carrot",
    85: "asparagus",
    87: "broccoli",
    88: "celery",
    89: "cilantro",    # cilantro mint → cilantro
    91: "cabbage",
    93: "onion",
    94: "pepper",
    95: "peas",        # green beans → peas
    96: "beans",       # French beans → beans

    # Setas / hongos
    97: "mushroom",    # king oyster mushroom
    98: "mushroom",    # shiitake
    99: "mushroom",    # enoki mushroom
    100: "mushroom",   # oyster mushroom
    101: "mushroom",   # white button mushroom

    # Otros relevantes
    52: "ketchup",     # sauce (genérico)
}

# Lista plana de ingredientes únicos que el modelo puede detectar
DETECTABLE_INGREDIENTS = sorted(set(FOODSEG_TO_INGREDIENT.values()))

# IDs de FoodSeg103 que usaremos para entrenamiento (filtro de clases relevantes)
TRAINING_CLASS_IDS = sorted(FOODSEG_TO_INGREDIENT.keys())

# Mapping compacto: class_id_yolo (0-based) → nombre ingrediente
# El modelo YOLO usa índices 0-based; este dict traduce el índice a nombre
YOLO_IDX_TO_INGREDIENT = {
    i: FOODSEG_TO_INGREDIENT[class_id]
    for i, class_id in enumerate(TRAINING_CLASS_IDS)
}

# Inverso: nombre ingrediente → lista de class_ids de FoodSeg103
INGREDIENT_TO_FOODSEG_IDS: dict = {}
for fid, ing in FOODSEG_TO_INGREDIENT.items():
    INGREDIENT_TO_FOODSEG_IDS.setdefault(ing, []).append(fid)

# Número de clases para entrenamiento
NUM_SEG_CLASSES = len(TRAINING_CLASS_IDS)


def foodseg_id_to_ingredient(class_id: int) -> str | None:
    """Convierte un class_id de FoodSeg103 al nombre de ingrediente normalizado."""
    return FOODSEG_TO_INGREDIENT.get(class_id)


def yolo_idx_to_ingredient(yolo_idx: int) -> str | None:
    """Convierte un índice YOLO (0-based) al nombre de ingrediente."""
    return YOLO_IDX_TO_INGREDIENT.get(yolo_idx)


if __name__ == "__main__":
    print(f"Clases FoodSeg103 mapeadas: {NUM_SEG_CLASSES}")
    print(f"Ingredientes únicos detectables: {len(DETECTABLE_INGREDIENTS)}")
    print(f"\nIngredientes: {', '.join(DETECTABLE_INGREDIENTS)}")
    print(f"\nMapping YOLO idx (primeros 10):")
    for idx, ing in list(YOLO_IDX_TO_INGREDIENT.items())[:10]:
        fid = TRAINING_CLASS_IDS[idx]
        print(f"  YOLO[{idx}] ← FoodSeg[{fid}] '{FOODSEG103_CATEGORY[fid]}' → '{ing}'")
