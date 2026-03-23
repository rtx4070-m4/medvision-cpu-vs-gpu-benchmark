"""
AI Medical Imaging - Inference Engine
=======================================
Production inference pipeline with preprocessing, batch inference,
confidence scoring, and result visualization.
"""

import time
import io
import json
import base64
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_model import get_model, ResNetMedical
from utils.logger import setup_logger

logger = setup_logger("inference", "logs/inference.log")


class MedicalInferenceEngine:
    """
    High-performance inference engine for medical image classification.
    Supports single and batch inference with GPU/CPU auto-selection.
    """

    CLASS_NAMES = ["Normal", "Pneumonia"]
    CLASS_DESCRIPTIONS = {
        "Normal": "No signs of pneumonia detected. Lung fields appear clear.",
        "Pneumonia": "Possible pneumonia detected. Opacity patterns present in lung fields.",
    }

    def __init__(self, model_path: Optional[str] = None,
                 model_name: str = "resnet",
                 device: Optional[str] = None,
                 num_classes: int = 2):

        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Inference engine on device: {self.device}")

        # Load model
        self.model = get_model(model_name, num_classes=num_classes, device=self.device)

        if model_path and Path(model_path).exists():
            self._load_weights(model_path)
        else:
            logger.warning("No model weights loaded — using randomly initialized weights")

        self.model.eval()

        # Preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.num_classes = num_classes

    def _load_weights(self, path: str):
        """Load model weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        logger.info(f"Loaded weights from {path}")

    def preprocess(self, image: Union[Image.Image, np.ndarray, str]) -> torch.Tensor:
        """Preprocess a single image for inference."""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise TypeError(f"Unsupported image type: {type(image)}")

        if image.mode != "RGB":
            image = image.convert("RGB")

        return self.transform(image).unsqueeze(0)

    @torch.no_grad()
    def predict(self, image: Union[Image.Image, np.ndarray, str],
                return_all: bool = False) -> Dict:
        """
        Run inference on a single image.

        Args:
            image: PIL Image, numpy array, or file path
            return_all: If True, return probabilities for all classes

        Returns:
            Dictionary with prediction results
        """
        start_time = time.perf_counter()

        tensor = self.preprocess(image).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        pred_class = probs.argmax().item()
        confidence = probs[pred_class].item()
        inference_time = (time.perf_counter() - start_time) * 1000

        result = {
            "predicted_class": self.CLASS_NAMES[pred_class],
            "predicted_index": pred_class,
            "confidence": round(confidence, 4),
            "inference_time_ms": round(inference_time, 2),
            "device": str(self.device),
            "description": self.CLASS_DESCRIPTIONS[self.CLASS_NAMES[pred_class]],
            "risk_level": self._get_risk_level(pred_class, confidence),
        }

        if return_all:
            result["all_probabilities"] = {
                self.CLASS_NAMES[i]: round(probs[i].item(), 4)
                for i in range(self.num_classes)
            }

        logger.info(
            f"Prediction: {result['predicted_class']} "
            f"(conf={confidence:.3f}, time={inference_time:.1f}ms)"
        )

        return result

    @torch.no_grad()
    def predict_batch(self, images: List[Union[Image.Image, str]],
                      batch_size: int = 16) -> List[Dict]:
        """
        Run inference on a batch of images.

        Args:
            images: List of PIL images or file paths
            batch_size: Processing batch size

        Returns:
            List of prediction dictionaries
        """
        all_results = []
        total_time = 0.0

        for i in range(0, len(images), batch_size):
            batch_imgs = images[i:i + batch_size]
            tensors = [self.preprocess(img) for img in batch_imgs]
            batch_tensor = torch.cat(tensors, dim=0).to(self.device)

            start = time.perf_counter()
            logits = self.model(batch_tensor)
            elapsed = time.perf_counter() - start
            total_time += elapsed

            probs = F.softmax(logits, dim=1)

            for j in range(probs.shape[0]):
                pred_class = probs[j].argmax().item()
                confidence = probs[j][pred_class].item()

                all_results.append({
                    "predicted_class": self.CLASS_NAMES[pred_class],
                    "predicted_index": pred_class,
                    "confidence": round(confidence, 4),
                    "all_probabilities": {
                        self.CLASS_NAMES[k]: round(probs[j][k].item(), 4)
                        for k in range(self.num_classes)
                    }
                })

        logger.info(
            f"Batch inference: {len(images)} images in {total_time*1000:.2f}ms "
            f"({len(images)/total_time:.1f} img/s)"
        )

        return all_results

    def _get_risk_level(self, pred_class: int, confidence: float) -> str:
        """Determine clinical risk level based on prediction and confidence."""
        if pred_class == 0:  # Normal
            if confidence > 0.9:
                return "LOW"
            elif confidence > 0.7:
                return "LOW-MODERATE"
            else:
                return "UNCERTAIN"
        else:  # Pneumonia
            if confidence > 0.9:
                return "HIGH"
            elif confidence > 0.7:
                return "MODERATE-HIGH"
            else:
                return "MODERATE"

    def predict_from_bytes(self, image_bytes: bytes) -> Dict:
        """Accept raw image bytes (for API endpoints)."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.predict(image, return_all=True)

    def predict_from_base64(self, b64_string: str) -> Dict:
        """Accept base64-encoded image string (for web API)."""
        if b64_string.startswith("data:image"):
            b64_string = b64_string.split(",")[1]
        image_bytes = base64.b64decode(b64_string)
        return self.predict_from_bytes(image_bytes)

    def warmup(self, n_runs: int = 3):
        """Warmup the model with dummy data to stabilize performance."""
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        logger.info("Warming up model...")
        for _ in range(n_runs):
            with torch.no_grad():
                self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        logger.info("Warmup complete")

    def get_model_info(self) -> Dict:
        """Return model metadata."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "model_class": self.model.__class__.__name__,
            "device": str(self.device),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "num_classes": self.num_classes,
            "class_names": self.CLASS_NAMES,
            "input_size": "224x224x3",
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    engine = MedicalInferenceEngine(model_name="resnet")
    engine.warmup()

    # Test with a synthetic image
    from utils.data_utils import SyntheticMedicalDataset
    ds = SyntheticMedicalDataset(n_samples=5)
    pil_images = [ds._generate_xray(i % 2) for i in range(5)]

    # Single prediction
    result = engine.predict(pil_images[0], return_all=True)
    print(f"\nSingle prediction: {json.dumps(result, indent=2)}")

    # Batch prediction
    batch_results = engine.predict_batch(pil_images, batch_size=4)
    print(f"\nBatch prediction (5 images):")
    for i, r in enumerate(batch_results):
        print(f"  [{i}] {r['predicted_class']} ({r['confidence']:.3f})")

    print(f"\nModel info: {json.dumps(engine.get_model_info(), indent=2)}")
