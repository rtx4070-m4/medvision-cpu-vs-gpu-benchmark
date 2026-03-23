"""
AI Medical Imaging - Model Training Pipeline
============================================
Complete training pipeline with validation, checkpointing,
early stopping, and TensorBoard logging.
"""

import os
import time
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_model import get_model
from utils.logger import setup_logger
from utils.data_utils import MedicalImageDataset, get_transforms

logger = setup_logger("trainer", "logs/training.log")


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class MedicalTrainer:
    """
    Full training orchestrator for medical imaging models.
    Handles training, validation, checkpointing, and metrics.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.get("use_gpu", True) else "cpu"
        )
        logger.info(f"Training device: {self.device}")

        # Setup directories
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "results/checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        self.model = get_model(
            model_name=config.get("model_name", "resnet"),
            num_classes=config.get("num_classes", 2),
            device=self.device
        )

        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(config.get("class_weights", [1.0, 1.0])).to(self.device)
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        # TensorBoard
        self.writer = SummaryWriter(
            log_dir=config.get("tensorboard_dir", "logs/tensorboard")
        )

        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.train_history: Dict[str, List] = {
            "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
        }
        self.early_stopping = EarlyStopping(
            patience=config.get("patience", 10)
        )

    def _build_optimizer(self) -> optim.Optimizer:
        lr = self.config.get("learning_rate", 1e-4)
        weight_decay = self.config.get("weight_decay", 1e-4)
        optimizer_name = self.config.get("optimizer", "adam")

        if optimizer_name == "adam":
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "sgd":
            return optim.SGD(self.model.parameters(), lr=lr,
                             momentum=0.9, weight_decay=weight_decay)
        elif optimizer_name == "adamw":
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def _build_scheduler(self):
        scheduler_name = self.config.get("scheduler", "cosine")
        if scheduler_name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.get("epochs", 50)
            )
        elif scheduler_name == "step":
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        elif scheduler_name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=5, factor=0.5
            )
        return None

    def train_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """Run one training epoch. Returns (loss, accuracy)."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "acc": f"{100. * correct / total:.2f}%"
            })

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def validate_epoch(self, loader: DataLoader) -> Tuple[float, float, Dict]:
        """Run validation. Returns (loss, accuracy, metrics_dict)."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        for images, labels in tqdm(loader, desc=f"Epoch {self.current_epoch+1} [Val]"):
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        accuracy = (all_preds == all_labels).mean()

        metrics = {
            "accuracy": float(accuracy),
            "loss": total_loss / len(loader),
        }

        if len(np.unique(all_labels)) > 1:
            try:
                metrics["auc_roc"] = float(roc_auc_score(all_labels, all_probs))
                report = classification_report(
                    all_labels, all_preds,
                    target_names=self.config.get("class_names", ["Normal", "Pneumonia"]),
                    output_dict=True
                )
                metrics["classification_report"] = report
            except Exception as e:
                logger.warning(f"Metrics computation error: {e}")

        return total_loss / len(loader), accuracy, metrics

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "train_history": self.train_history,
            "config": self.config,
        }

        path = self.checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"✅ New best model saved: val_acc={self.best_val_acc:.4f}")

    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_acc = checkpoint["best_val_acc"]
        self.train_history = checkpoint["train_history"]
        logger.info(f"Resumed from epoch {self.current_epoch}")

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        """Full training loop."""
        epochs = self.config.get("epochs", 50)
        logger.info(f"Starting training for {epochs} epochs on {self.device}")

        start_time = time.time()

        for epoch in range(epochs):
            self.current_epoch = epoch

            # Training
            train_loss, train_acc = self.train_epoch(train_loader)

            # Validation
            val_loss, val_acc, metrics = self.validate_epoch(val_loader)

            # Scheduler step
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Track history
            self.train_history["train_loss"].append(train_loss)
            self.train_history["val_loss"].append(val_loss)
            self.train_history["train_acc"].append(train_acc)
            self.train_history["val_acc"].append(val_acc)

            # TensorBoard logging
            self.writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
            self.writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
            self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)

            # Checkpointing
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            if (epoch + 1) % self.config.get("save_every", 5) == 0 or is_best:
                self.save_checkpoint(is_best=is_best)

            logger.info(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f} | "
                f"AUC: {metrics.get('auc_roc', 0):.4f}"
            )

            # Early stopping
            if self.early_stopping(val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break

        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s | Best Val Acc: {self.best_val_acc:.4f}")

        # Save training history
        history_path = Path("results") / "training_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w") as f:
            json.dump(self.train_history, f, indent=2)

        self.writer.close()
        return self.train_history


def parse_args():
    parser = argparse.ArgumentParser(description="Train Medical Imaging Model")
    parser.add_argument("--model", default="resnet", choices=["custom", "resnet", "efficientnet"])
    parser.add_argument("--data-dir", default="python/data/chest_xray")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-gpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = {
        "model_name": args.model,
        "data_dir": args.data_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "use_gpu": not args.no_gpu,
        "num_classes": 2,
        "class_names": ["Normal", "Pneumonia"],
        "class_weights": [1.0, 1.5],
        "optimizer": "adamw",
        "scheduler": "cosine",
        "patience": 10,
        "checkpoint_dir": "results/checkpoints",
        "tensorboard_dir": "logs/tensorboard",
        "save_every": 5,
        "weight_decay": 1e-4,
    }

    # Load data
    from utils.data_utils import MedicalImageDataset, get_transforms, create_synthetic_dataset

    train_tf, val_tf = get_transforms(img_size=224)
    dataset = create_synthetic_dataset(n_samples=1000, img_size=224)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0)

    trainer = MedicalTrainer(config)
    history = trainer.train(train_loader, val_loader)
    print("Training complete!")
    print(f"Best Validation Accuracy: {trainer.best_val_acc:.4f}")
