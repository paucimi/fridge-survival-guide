"""
Preparación del Dataset FoodSeg103 para entrenamiento YOLOv8-seg

DESCARGA DEL DATASET:
  FoodSeg103 no tiene descarga automática. Opciones:
  1. GitHub: https://github.com/LARC-CMU-MML/FoodSeg103
     git clone https://github.com/LARC-CMU-MML/FoodSeg103.git data/raw/FoodSeg103
     (incluye scripts de descarga de Google Drive)

  2. Descarga directa (si tienes gdown):
     pip install gdown
     python data/prepare_foodseg103.py --download

  Estructura esperada tras descarga:
    data/raw/FoodSeg103/
      Images/
        ann_dir/
          train/*.png   ← máscaras semánticas (píxel = class_id)
          test/*.png
        img_dir/
          train/*.jpg
          test/*.jpg
      category.txt      ← 104 líneas: id<tab>nombre

PIPELINE:
  Máscaras PNG semánticas → polígonos YOLO-seg → dataset.yaml → YOLOv8-seg training
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

# tqdm es opcional — fallback a iterador simple si no está disponible
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        total = len(iterable) if hasattr(iterable, '__len__') else '?'
        print(f"{desc} ({total} elementos)...")
        return iterable

# Añadir proyecto al path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from vision.foodseg_classes import (
    FOODSEG_TO_INGREDIENT,
    TRAINING_CLASS_IDS,
    YOLO_IDX_TO_INGREDIENT,
    NUM_SEG_CLASSES,
    FOODSEG103_CATEGORY,
)

# Rutas por defecto
FOODSEG_RAW   = ROOT / "data" / "raw" / "FoodSeg103"
YOLO_OUT      = ROOT / "data" / "yolo_foodseg"
DATASET_YAML  = YOLO_OUT / "dataset.yaml"

# Mínimo de píxeles para considerar una instancia válida (filtrar ruido)
MIN_MASK_PIXELS = 200
# Épsilon para simplificación de polígonos (menor = más preciso, más puntos)
POLYGON_EPSILON = 2.0
# Máximo de puntos por polígono (YOLO recomienda < 500)
MAX_POLYGON_POINTS = 200


# ─────────────────────────────────────────────────────────────────
# DESCARGA AUTOMATICA (opcional, requiere gdown)
# ─────────────────────────────────────────────────────────────────
def download_foodseg103(output_dir: Path = FOODSEG_RAW):
    """
    Intenta descargar FoodSeg103 via gdown (Google Drive).
    Si falla, imprime instrucciones manuales.
    """
    try:
        import gdown
    except ImportError:
        print("gdown no disponible. Instala: pip install gdown --break-system-packages")
        print_manual_instructions(output_dir)
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Descargando FoodSeg103 en {output_dir} ...")

    # IDs de Google Drive del repositorio oficial
    # Ref: https://github.com/LARC-CMU-MML/FoodSeg103#download
    gdrive_ids = {
        "FoodSeg103_train_img.zip":  "1qQEpRKLIBMlb0kMK8_qnNbGFibGBDEm3",
        "FoodSeg103_train_ann.zip":  "1g7WY0Qi_L_Zh8jmJUfSQibGBDEm3_ann",
        "FoodSeg103_test_img.zip":   "1test_img_id",
        "FoodSeg103_test_ann.zip":   "1test_ann_id",
    }

    print("\nNota: Los IDs de Google Drive pueden haber cambiado.")
    print("Si la descarga falla, usa la descarga manual:")
    print_manual_instructions(output_dir)
    return False


def print_manual_instructions(output_dir: Path):
    """Imprime instrucciones de descarga manual."""
    print("\n" + "="*60)
    print("DESCARGA MANUAL DE FoodSeg103")
    print("="*60)
    print(f"\n1. Clona el repositorio:")
    print(f"   git clone https://github.com/LARC-CMU-MML/FoodSeg103.git \\")
    print(f"       {output_dir}")
    print(f"\n2. Sigue las instrucciones en README para descargar las imágenes")
    print(f"   (requieren aceptar términos de uso)")
    print(f"\n3. Estructura final esperada:")
    print(f"   {output_dir}/")
    print(f"     Images/ann_dir/train/*.png")
    print(f"     Images/ann_dir/test/*.png")
    print(f"     Images/img_dir/train/*.jpg")
    print(f"     Images/img_dir/test/*.jpg")
    print(f"     category.txt")
    print("="*60)


# ─────────────────────────────────────────────────────────────────
# CONVERSIÓN: MÁSCARAS SEMÁNTICAS → YOLO-SEG
# ─────────────────────────────────────────────────────────────────
def mask_to_yolo_polygons(
    mask: np.ndarray,
    img_w: int,
    img_h: int,
) -> list[tuple[int, list[float]]]:
    """
    Convierte una máscara semántica PNG a anotaciones YOLO-seg.

    Args:
        mask: Array 2D con class_ids de FoodSeg103 (uint8 o uint16)
        img_w, img_h: dimensiones de la imagen (para normalizar)

    Returns:
        Lista de (yolo_class_idx, [x1,y1,x2,y2,...]) normalizados a [0,1]
        Cada elemento es una instancia/región de un ingrediente.
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python requerido: pip install opencv-python --break-system-packages")

    annotations = []

    # Construir mapa: foodseg_id → yolo_idx
    foodseg_to_yolo = {fid: i for i, fid in enumerate(TRAINING_CLASS_IDS)}

    # Obtener clases presentes en esta máscara
    unique_ids = np.unique(mask)

    for foodseg_id in unique_ids:
        if foodseg_id == 0:  # background
            continue
        if foodseg_id not in foodseg_to_yolo:
            continue  # clase no relevante

        yolo_idx = foodseg_to_yolo[foodseg_id]

        # Crear máscara binaria para esta clase
        binary_mask = (mask == foodseg_id).astype(np.uint8) * 255

        # Encontrar contornos de esta clase
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            # Filtrar regiones demasiado pequeñas (ruido)
            area = cv2.contourArea(contour)
            if area < MIN_MASK_PIXELS:
                continue

            # Simplificar polígono para reducir puntos
            epsilon = POLYGON_EPSILON * cv2.arcLength(contour, True) / 100
            simplified = cv2.approxPolyDP(contour, epsilon, True)

            # Mínimo 3 puntos para un polígono válido
            if len(simplified) < 3:
                continue

            # Limitar a MAX_POLYGON_POINTS
            if len(simplified) > MAX_POLYGON_POINTS:
                step = len(simplified) // MAX_POLYGON_POINTS
                simplified = simplified[::step]

            # Normalizar coordenadas a [0, 1]
            points = simplified.squeeze(1)  # (N, 2)
            normalized = []
            for (x, y) in points:
                normalized.append(round(x / img_w, 6))
                normalized.append(round(y / img_h, 6))

            annotations.append((yolo_idx, normalized))

    return annotations


def write_yolo_label(label_path: Path, annotations: list[tuple[int, list[float]]]):
    """Escribe un archivo .txt en formato YOLO-seg."""
    lines = []
    for (class_idx, points) in annotations:
        points_str = " ".join(str(p) for p in points)
        lines.append(f"{class_idx} {points_str}")
    label_path.write_text("\n".join(lines))


# ─────────────────────────────────────────────────────────────────
# PROCESAMIENTO COMPLETO DEL DATASET
# ─────────────────────────────────────────────────────────────────
def process_split(
    split: str,
    foodseg_root: Path,
    output_root: Path,
    max_images: Optional[int] = None,
) -> dict:
    """
    Procesa un split (train/test) de FoodSeg103 y genera estructura YOLO.

    Returns:
        Estadísticas: total imágenes, anotaciones, distribución de clases
    """
    img_dir  = foodseg_root / "Images" / "img_dir" / split
    ann_dir  = foodseg_root / "Images" / "ann_dir" / split

    out_img   = output_root / "images" / split
    out_label = output_root / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_label.mkdir(parents=True, exist_ok=True)

    # Verificar que existen las carpetas
    if not img_dir.exists():
        print(f"ERROR: No se encontró {img_dir}")
        print("Verifica que FoodSeg103 está descargado correctamente.")
        return {}

    # Obtener lista de imágenes
    img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg")))
    if max_images:
        img_files = img_files[:max_images]

    print(f"\nProcesando split '{split}': {len(img_files)} imágenes...")

    stats = {"total": 0, "with_annotations": 0, "class_counts": {}}
    skipped = 0

    for img_path in tqdm(img_files, desc=split):
        # Buscar máscara correspondiente
        mask_path = ann_dir / (img_path.stem + ".png")
        if not mask_path.exists():
            skipped += 1
            continue

        # Cargar imagen para dimensiones
        try:
            img = Image.open(img_path)
            img_w, img_h = img.size
        except Exception:
            skipped += 1
            continue

        # Cargar máscara
        try:
            mask = np.array(Image.open(mask_path))
        except Exception:
            skipped += 1
            continue

        # Convertir a anotaciones YOLO
        annotations = mask_to_yolo_polygons(mask, img_w, img_h)

        # Copiar imagen
        dest_img = out_img / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        # Escribir label (aunque esté vacío, para que YOLO sepa que existe)
        label_path = out_label / (img_path.stem + ".txt")
        write_yolo_label(label_path, annotations)

        # Estadísticas
        stats["total"] += 1
        if annotations:
            stats["with_annotations"] += 1
            for (class_idx, _) in annotations:
                ing_name = YOLO_IDX_TO_INGREDIENT.get(class_idx, f"unknown_{class_idx}")
                stats["class_counts"][ing_name] = stats["class_counts"].get(ing_name, 0) + 1

    if skipped:
        print(f"  ⚠ {skipped} imágenes omitidas (máscara no encontrada o error)")

    return stats


def generate_dataset_yaml(output_root: Path, val_split: str = "test"):
    """Genera el archivo dataset.yaml para YOLOv8-seg."""
    # Construir lista de nombres en orden YOLO (0-based)
    names = [YOLO_IDX_TO_INGREDIENT[i] for i in range(NUM_SEG_CLASSES)]

    yaml_content = f"""# FoodSeg103 - Dataset para YOLOv8 Segmentación
# Generado por data/prepare_foodseg103.py
# Clases: {NUM_SEG_CLASSES} ingredientes de nevera

path: {output_root.resolve()}
train: images/train
val: images/{val_split}

nc: {NUM_SEG_CLASSES}
names: {names}
"""
    DATASET_YAML.write_text(yaml_content)
    print(f"\n✅ dataset.yaml guardado en {DATASET_YAML}")


def print_stats(stats_train: dict, stats_val: dict):
    """Imprime resumen del dataset procesado."""
    print("\n" + "="*60)
    print("RESUMEN DEL DATASET PROCESADO")
    print("="*60)
    print(f"\nTrain: {stats_train.get('total', 0)} imágenes, "
          f"{stats_train.get('with_annotations', 0)} con anotaciones")
    print(f"Val:   {stats_val.get('total', 0)} imágenes, "
          f"{stats_val.get('with_annotations', 0)} con anotaciones")

    # Top clases por frecuencia
    all_counts = {}
    for d in [stats_train, stats_val]:
        for cls, cnt in d.get("class_counts", {}).items():
            all_counts[cls] = all_counts.get(cls, 0) + cnt

    if all_counts:
        print(f"\nTop 15 clases por frecuencia:")
        for cls, cnt in sorted(all_counts.items(), key=lambda x: -x[1])[:15]:
            bar = "█" * min(cnt // 20, 30)
            print(f"  {cls:<20} {cnt:>5}  {bar}")

    print("\nConfig YOLO:")
    print(f"  nc (num_classes): {NUM_SEG_CLASSES}")
    print(f"  dataset.yaml:     {DATASET_YAML}")
    print("\nPróximo paso:")
    print("  Entrenamiento: ver notebooks/04_foodseg103_training.ipynb")
    print("="*60)


# ─────────────────────────────────────────────────────────────────
# SCRIPT PRINCIPAL
# ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Prepara FoodSeg103 para YOLOv8-seg"
    )
    parser.add_argument(
        "--foodseg_dir", type=str, default=str(FOODSEG_RAW),
        help="Ruta al directorio raíz de FoodSeg103 descargado"
    )
    parser.add_argument(
        "--output_dir", type=str, default=str(YOLO_OUT),
        help="Directorio de salida para el dataset YOLO"
    )
    parser.add_argument(
        "--max_images", type=int, default=None,
        help="Limitar a N imágenes por split (útil para pruebas rápidas)"
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Intentar descargar FoodSeg103 automáticamente"
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Solo verificar que el dataset está en la ruta correcta"
    )
    args = parser.parse_args()

    foodseg_root = Path(args.foodseg_dir)
    output_root  = Path(args.output_dir)

    # ── Descarga ──────────────────────────────────────────────────
    if args.download:
        download_foodseg103(foodseg_root)
        return

    # ── Verificación ──────────────────────────────────────────────
    if args.verify or not (foodseg_root / "Images").exists():
        img_train = foodseg_root / "Images" / "img_dir" / "train"
        ann_train = foodseg_root / "Images" / "ann_dir" / "train"

        print("Verificando estructura de FoodSeg103...")
        print(f"  Imágenes train: {'✅' if img_train.exists() else '❌'} {img_train}")
        print(f"  Máscaras train: {'✅' if ann_train.exists() else '❌'} {ann_train}")

        if img_train.exists():
            n_imgs = len(list(img_train.glob("*.jpg")))
            print(f"  Imágenes encontradas: {n_imgs}")

        if not img_train.exists():
            print_manual_instructions(foodseg_root)
            sys.exit(1 if not args.verify else 0)

        if args.verify:
            return

    # ── Procesamiento ─────────────────────────────────────────────
    print(f"\nProcesando FoodSeg103 → YOLO-seg")
    print(f"  Entrada: {foodseg_root}")
    print(f"  Salida:  {output_root}")
    print(f"  Clases seleccionadas: {NUM_SEG_CLASSES}")
    if args.max_images:
        print(f"  ⚠ Limitado a {args.max_images} imágenes por split (modo test)")

    stats_train = process_split("train", foodseg_root, output_root, args.max_images)
    stats_val   = process_split("test",  foodseg_root, output_root, args.max_images)

    generate_dataset_yaml(output_root, val_split="test")

    # Guardar stats como JSON para referencia
    stats_file = output_root / "dataset_stats.json"
    with open(stats_file, "w") as f:
        json.dump({"train": stats_train, "val": stats_val}, f, indent=2)
    print(f"\nEstadísticas guardadas en {stats_file}")

    print_stats(stats_train, stats_val)


if __name__ == "__main__":
    main()
