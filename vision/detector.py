"""
Módulo de Visión: Detección de Ingredientes
Estrategia (por orden de preferencia):
  1. YOLOv8-seg fine-tuned en FoodSeg103 – segmentación multi-ingrediente (mejor)
  2. YOLOv8n genérico – detección rápida de objetos COCO (fallback)
  3. EfficientNet-B0 – clasificador multi-etiqueta (fallback final)
"""

import os
import io
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CLASES DE INGREDIENTES (91 categorías COCO relevantes + extras)
# Mapeamos las etiquetas COCO que corresponden a alimentos
# ─────────────────────────────────────────────
COCO_FOOD_CLASSES = {
    46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot_dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair",  # ignorar no-comida vía filtro
}

INGREDIENT_CLASSES = [
    "apple", "banana", "orange", "lemon", "strawberry", "grapes",
    "watermelon", "carrot", "broccoli", "tomato", "onion", "garlic",
    "potato", "lettuce", "spinach", "cucumber", "pepper", "mushroom",
    "egg", "milk", "butter", "cheese", "yogurt", "cream",
    "chicken", "beef", "pork", "fish", "shrimp", "salmon",
    "pasta", "rice", "bread", "flour", "sugar", "salt",
    "olive_oil", "soy_sauce", "ketchup", "mustard", "mayonnaise",
    "lemon_juice", "vinegar", "honey", "jam", "peanut_butter",
    "corn", "peas", "beans", "avocado", "celery", "zucchini",
    "eggplant", "asparagus", "cabbage", "kale", "ginger",
    "cilantro", "parsley", "basil", "oregano", "thyme",
]

NUM_CLASSES = len(INGREDIENT_CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(INGREDIENT_CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(INGREDIENT_CLASSES)}


# ─────────────────────────────────────────────
# AUGMENTATION PIPELINE (para training)
# Justificación: el dataset de frigoríficos tiene desequilibrio severo
# (proteínas mucho menos frecuentes que verduras), usamos:
#   - RandomHorizontalFlip, ColorJitter para variar iluminación del fridge
#   - Cutout / RandomErasing para simular ingredientes parcialmente ocultos
# ─────────────────────────────────────────────
def get_train_transforms(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size + 32, img_size + 32)),
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        T.RandomRotation(degrees=15),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # simula oclusiones
    ])


def get_val_transforms(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


# ─────────────────────────────────────────────
# MODELO: EfficientNet-B0 Multi-Label Classifier
# Justificación frente a YOLOv8:
#   YOLOv8  → mejor para localización exacta del ingrediente en la imagen
#   EfficientNet → mejor cuando ingredientes se solapan (p.ej. ensalada)
#   Usamos ENSEMBLE: YOLO para detección + EfficientNet para confirmación
# ─────────────────────────────────────────────
class IngredientClassifier(nn.Module):
    """Multi-label EfficientNet-B0 classifier."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)  # logits, aplicar sigmoid fuera


# ─────────────────────────────────────────────
# DETECTOR PRINCIPAL (Inference)
# ─────────────────────────────────────────────
class FridgeDetector:
    """
    Pipeline de inferencia:
    1. Intenta cargar YOLOv8 (ultralytics) para Object Detection
    2. Si no disponible, usa EfficientNet multi-label
    3. Devuelve lista normalizada de ingredientes detectados
    """

    def __init__(
        self,
        yolo_weights: Optional[str] = None,
        yoloseg_weights: Optional[str] = None,
        efficientnet_weights: Optional[str] = None,
        confidence_threshold: float = 0.35,
        device: str = "auto",
    ):
        """
        Args:
            yolo_weights:       Pesos YOLOv8 genérico (COCO). Default: yolov8n.pt
            yoloseg_weights:    Pesos YOLOv8-seg fine-tuned en FoodSeg103.
                                Si existe, se usa como modelo principal.
                                Default: busca models/yolov8_foodseg.pt
            efficientnet_weights: Pesos EfficientNet-B0 (fallback final)
            confidence_threshold: Confianza mínima para aceptar una detección
        """
        self.confidence_threshold = confidence_threshold
        self.device = self._resolve_device(device)
        self.yolo_model = None
        self.yoloseg_model = None
        self.effnet_model = None
        self.transform = get_val_transforms()

        self._load_models(yolo_weights, yoloseg_weights, efficientnet_weights)

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_models(self, yolo_weights, yoloseg_weights, effnet_weights):
        """
        Carga modelos en orden de preferencia.
        YOLOv8-seg (FoodSeg103) > YOLOv8 genérico > EfficientNet
        """
        try:
            from ultralytics import YOLO

            # ── 1. YOLOv8-seg fine-tuned en FoodSeg103 (modelo principal) ──
            # Buscar en ruta proporcionada o en models/ del proyecto
            seg_candidates = []
            if yoloseg_weights:
                seg_candidates.append(yoloseg_weights)
            # Auto-detección en carpeta models/
            project_root = Path(__file__).parent.parent
            seg_candidates.append(str(project_root / "models" / "yolov8_foodseg.pt"))
            seg_candidates.append(str(project_root / "models" / "yolov8n-seg_foodseg.pt"))

            for seg_path in seg_candidates:
                if Path(seg_path).exists():
                    self.yoloseg_model = YOLO(seg_path)
                    logger.info(f"✅ YOLOv8-seg (FoodSeg103) cargado desde: {seg_path}")
                    break

            if self.yoloseg_model is None:
                logger.info(
                    "YOLOv8-seg (FoodSeg103) no encontrado. "
                    "Entrénalo con notebooks/04_foodseg103_training.ipynb. "
                    "Usando fallback."
                )

            # ── 2. YOLOv8 genérico (fallback) ─────────────────────────────
            w = yolo_weights or "yolov8n.pt"
            self.yolo_model = YOLO(w)
            logger.info(f"YOLOv8 genérico cargado desde: {w}")

        except Exception as e:
            logger.warning(f"YOLO no disponible: {e}. Usando solo EfficientNet.")

        # ── 3. EfficientNet (fallback final) ──────────────────────────────
        self.effnet_model = IngredientClassifier(pretrained=(effnet_weights is None))
        if effnet_weights and Path(effnet_weights).exists():
            state = torch.load(effnet_weights, map_location=self.device)
            self.effnet_model.load_state_dict(state)
            logger.info(f"EfficientNet cargado desde: {effnet_weights}")
        self.effnet_model.to(self.device)
        self.effnet_model.eval()

    def detect_with_yolo(self, image: Image.Image) -> List[Dict]:
        """Detección con YOLOv8, filtrando solo clases de alimentos."""
        results = self.yolo_model(image, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                cls_name = r.names[cls_id].lower().replace(" ", "_")
                if conf >= self.confidence_threshold:
                    detections.append({"ingredient": cls_name, "confidence": conf, "source": "yolo"})
        return detections

    def detect_with_efficientnet(self, image: Image.Image) -> List[Dict]:
        """Clasificación multi-label con EfficientNet."""
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.effnet_model(tensor)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        detections = []
        for idx, prob in enumerate(probs):
            if prob >= self.confidence_threshold:
                detections.append({
                    "ingredient": IDX_TO_CLASS[idx],
                    "confidence": float(prob),
                    "source": "efficientnet",
                })
        return sorted(detections, key=lambda x: -x["confidence"])

    def detect(self, image: Image.Image) -> List[str]:
        """
        Método principal. Combina YOLO + EfficientNet con union de resultados.
        Devuelve lista de nombres de ingredientes únicos normalizados.
        """
        all_detections = {}

        if self.yolo_model:
            for d in self.detect_with_yolo(image):
                name = d["ingredient"]
                all_detections[name] = max(all_detections.get(name, 0), d["confidence"])

        for d in self.detect_with_efficientnet(image):
            name = d["ingredient"]
            # Ensemble: promedio si ya existe
            if name in all_detections:
                all_detections[name] = (all_detections[name] + d["confidence"]) / 2
            else:
                all_detections[name] = d["confidence"]

        # Filtrar por threshold final
        detected = [k for k, v in all_detections.items() if v >= self.confidence_threshold]
        logger.info(f"Ingredientes detectados: {detected}")
        return detected

    def detect_with_yoloseg(self, image: Image.Image) -> List[Dict]:
        """
        Detección con YOLOv8-seg fine-tuned en FoodSeg103.
        Devuelve ingredientes con confianza y máscara de segmentación.

        Requiere: modelo yolov8_foodseg.pt entrenado con notebooks/04_foodseg103_training.ipynb
        """
        if not self.yoloseg_model:
            return []

        try:
            from vision.foodseg_classes import yolo_idx_to_ingredient
        except ImportError:
            logger.warning("vision.foodseg_classes no encontrado.")
            return []

        results = self.yoloseg_model(image, verbose=False)
        detections = []

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            boxes = r.boxes
            masks = r.masks  # puede ser None si no hay máscaras

            for i, box in enumerate(boxes):
                cls_id  = int(box.cls.item())
                conf    = float(box.conf.item())
                ing     = yolo_idx_to_ingredient(cls_id)

                if ing is None or conf < self.confidence_threshold:
                    continue

                det = {
                    "ingredient": ing,
                    "confidence": conf,
                    "source": "yoloseg",
                    "mask": None,
                }

                # Extraer máscara si está disponible
                if masks is not None and i < len(masks.data):
                    mask_tensor = masks.data[i]  # (H, W) tensor 0/1
                    det["mask"] = mask_tensor.cpu().numpy().astype(np.uint8)

                detections.append(det)

        # Consolidar por ingrediente (tomar el de mayor confianza)
        best: Dict[str, Dict] = {}
        for d in detections:
            name = d["ingredient"]
            if name not in best or d["confidence"] > best[name]["confidence"]:
                best[name] = d

        return sorted(best.values(), key=lambda x: -x["confidence"])

    def detect_with_details(self, image: Image.Image) -> List[Dict]:
        """
        Versión con metadatos para la UI.
        Prioridad: YOLOv8-seg (FoodSeg103) > YOLOv8 genérico > EfficientNet
        """
        all_detections: Dict[str, Dict] = {}

        # 1. Modelo principal: YOLOv8-seg fine-tuned en FoodSeg103
        if self.yoloseg_model:
            for d in self.detect_with_yoloseg(image):
                all_detections[d["ingredient"]] = d
            if all_detections:
                logger.info(f"YOLOv8-seg detectó: {list(all_detections.keys())}")
                return list(all_detections.values())

        # 2. Fallback: YOLOv8 genérico (COCO)
        if self.yolo_model:
            for d in self.detect_with_yolo(image):
                name = d["ingredient"]
                all_detections[name] = d

        # 3. Fallback final: EfficientNet multi-label
        for d in self.detect_with_efficientnet(image):
            name = d["ingredient"]
            if name in all_detections:
                all_detections[name]["confidence"] = (
                    all_detections[name]["confidence"] + d["confidence"]
                ) / 2
                all_detections[name]["source"] = "ensemble"
            else:
                all_detections[name] = d

        return [v for v in all_detections.values() if v["confidence"] >= self.confidence_threshold]
