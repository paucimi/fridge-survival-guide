"""
Entrenamiento del clasificador EfficientNet-B0
Manejo de desequilibrio de clases:
  - Pesos por clase inversamente proporcionales a su frecuencia
  - Focal Loss para penalizar más los ejemplos difíciles
  - Data Augmentation agresiva en clases minoritarias
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score

from vision.detector import (
    IngredientClassifier, INGREDIENT_CLASSES, CLASS_TO_IDX,
    get_train_transforms, get_val_transforms, NUM_CLASSES
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# FOCAL LOSS – para clases desbalanceadas
# Justificación: BCELoss estándar ignora ejemplos fáciles (clase mayoritaria)
# Focal Loss enfoca el aprendizaje en ejemplos difíciles (clases raras)
# ─────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class IngredientDataset(Dataset):
    """
    Espera estructura:
      data/
        images/  *.jpg
        labels.json  → {"image.jpg": ["tomato", "onion", ...]}
    """

    def __init__(self, image_dir: str, labels_file: str, split: str = "train"):
        self.image_dir = Path(image_dir)
        self.transforms = get_train_transforms() if split == "train" else get_val_transforms()

        with open(labels_file) as f:
            raw = json.load(f)

        self.samples = []
        for fname, ingredients in raw.items():
            label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
            for ing in ingredients:
                ing_norm = ing.lower().replace(" ", "_")
                if ing_norm in CLASS_TO_IDX:
                    label_vec[CLASS_TO_IDX[ing_norm]] = 1.0
            self.samples.append((fname, label_vec))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, label = self.samples[idx]
        img = Image.open(self.image_dir / fname).convert("RGB")
        return self.transforms(img), torch.tensor(label)

    def compute_class_weights(self) -> torch.Tensor:
        """Calcula pesos inversamente proporcionales a frecuencia de clase."""
        counts = np.zeros(NUM_CLASSES)
        for _, label in self.samples:
            counts += label
        counts = np.maximum(counts, 1)  # evitar división por cero
        weights = len(self.samples) / (NUM_CLASSES * counts)
        return torch.tensor(weights, dtype=torch.float32)


# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────
class Trainer:
    def __init__(
        self,
        data_dir: str = "data",
        output_dir: str = "models",
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 1e-4,
        device: str = "auto",
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu"
        )
        logger.info(f"Usando dispositivo: {self.device}")

    def run(self):
        # Datasets
        train_ds = IngredientDataset(
            self.data_dir / "images",
            self.data_dir / "labels_train.json",
            split="train"
        )
        val_ds = IngredientDataset(
            self.data_dir / "images",
            self.data_dir / "labels_val.json",
            split="val"
        )

        # WeightedRandomSampler para oversampling de clases raras
        class_weights = train_ds.compute_class_weights()
        sample_weights = []
        for _, label in train_ds.samples:
            w = float((label * class_weights.numpy()).sum())
            sample_weights.append(max(w, 0.1))
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, sampler=sampler, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=4)

        # Modelo
        model = IngredientClassifier(pretrained=True).to(self.device)

        # Congelar backbone inicialmente (fine-tuning progresivo)
        for param in model.backbone.features.parameters():
            param.requires_grad = False

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=self.lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = FocalLoss(alpha=0.25, gamma=2.0)

        best_f1 = 0.0
        for epoch in range(self.epochs):
            # Descongelar backbone después de epoch 5
            if epoch == 5:
                for param in model.backbone.features.parameters():
                    param.requires_grad = True
                optimizer.add_param_group({"params": model.backbone.features.parameters(), "lr": self.lr * 0.1})
                logger.info("Backbone descongelado para fine-tuning completo.")

            train_loss = self._train_epoch(model, train_loader, optimizer, criterion)
            val_metrics = self._eval_epoch(model, val_loader)
            scheduler.step()

            logger.info(
                f"Epoch {epoch+1}/{self.epochs} | Loss: {train_loss:.4f} | "
                f"F1: {val_metrics['f1']:.4f} | Prec: {val_metrics['precision']:.4f} | "
                f"Rec: {val_metrics['recall']:.4f}"
            )

            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                torch.save(model.state_dict(), self.output_dir / "efficientnet_best.pt")
                logger.info(f"  → Mejor modelo guardado (F1={best_f1:.4f})")

        logger.info(f"Entrenamiento completado. Mejor F1: {best_f1:.4f}")

    def _train_epoch(self, model, loader, optimizer, criterion) -> float:
        model.train()
        total_loss = 0.0
        for imgs, labels in loader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    def _eval_epoch(self, model, loader) -> Dict:
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(self.device)
                probs = torch.sigmoid(model(imgs)).cpu().numpy()
                preds = (probs >= 0.35).astype(int)
                all_preds.append(preds)
                all_targets.append(labels.numpy().astype(int))

        y_pred = np.vstack(all_preds)
        y_true = np.vstack(all_targets)
        return {
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    trainer = Trainer(epochs=30, batch_size=32)
    trainer.run()
