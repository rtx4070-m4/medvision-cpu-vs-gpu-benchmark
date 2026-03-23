"""
AI Medical Imaging - CNN Model for Pneumonia Detection
======================================================
Production-grade convolutional neural network with transfer learning
using ResNet-50 backbone for chest X-ray pneumonia classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class MedicalCNN(nn.Module):
    """
    Custom CNN for medical image classification.
    Architecture: Conv blocks → Global Average Pooling → FC layers
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super(MedicalCNN, self).__init__()

        # Feature extraction blocks
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Extract intermediate feature maps for visualization."""
        return self.features(x)


class ResNetMedical(nn.Module):
    """
    Transfer learning model using ResNet-50 pre-trained on ImageNet.
    Fine-tuned for medical image classification.
    """

    def __init__(self, num_classes: int = 2, freeze_backbone: bool = False):
        super(ResNetMedical, self).__init__()

        # Load pre-trained ResNet-50
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Optionally freeze backbone layers
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False

        # Remove original FC layer
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        logger.info(f"ResNetMedical initialized with {num_classes} classes, freeze={freeze_backbone}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x

    def get_cam(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate Class Activation Maps (CAM) for interpretability.
        Returns predictions and CAM heatmap.
        """
        features = self.backbone(x)
        gap = self.global_avg_pool(features)
        logits = self.classifier(gap.view(gap.size(0), -1))

        # Get weights from last FC layer
        weights = list(self.classifier.parameters())[-2]
        pred_class = logits.argmax(dim=1)

        batch_size, channels, h, w = features.shape
        cam = torch.zeros(batch_size, h, w, device=x.device)

        for i in range(batch_size):
            class_weights = weights[pred_class[i]]
            cam[i] = (class_weights.unsqueeze(1).unsqueeze(2) * features[i]).sum(0)

        cam = F.relu(cam)
        cam_min = cam.view(batch_size, -1).min(1)[0].view(batch_size, 1, 1)
        cam_max = cam.view(batch_size, -1).max(1)[0].view(batch_size, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return logits, cam


class EfficientNetMedical(nn.Module):
    """
    EfficientNet-B3 based model for high-accuracy medical imaging.
    """

    def __init__(self, num_classes: int = 2):
        super(EfficientNetMedical, self).__init__()

        backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

        # Keep all layers except classifier
        self.backbone = backbone.features
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # New classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(1536, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.avg_pool(x)
        x = self.classifier(x)
        return x


def get_model(model_name: str = "resnet", num_classes: int = 2,
              device: Optional[torch.device] = None) -> nn.Module:
    """
    Factory function to create and initialize a model.

    Args:
        model_name: 'custom', 'resnet', or 'efficientnet'
        num_classes: Number of output classes
        device: Target device (cpu or cuda)

    Returns:
        Initialized model on target device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_map = {
        "custom": MedicalCNN,
        "resnet": ResNetMedical,
        "efficientnet": EfficientNetMedical,
    }

    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(model_map.keys())}")

    model = model_map[model_name](num_classes=num_classes)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {model_name} | Total params: {total_params:,} | Trainable: {trainable_params:,}")

    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    device = torch.device("cpu")
    batch = torch.randn(4, 3, 224, 224).to(device)

    for name in ["custom", "resnet", "efficientnet"]:
        model = get_model(name, num_classes=2, device=device)
        out = model(batch)
        print(f"{name}: input={batch.shape} → output={out.shape}")
