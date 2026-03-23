"""
AI Medical Imaging - Data Utilities
=====================================
Dataset classes, data loaders, augmentation pipelines,
and synthetic data generation for testing without real datasets.
"""

import os
import random
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFilter
import logging

logger = logging.getLogger(__name__)


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Build training and validation transform pipelines.
    Training uses augmentation; validation uses only normalization.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, val_transform


class MedicalImageDataset(Dataset):
    """
    PyTorch Dataset for medical image classification.
    Expects folder structure: data_dir/class_name/*.jpg|png
    """

    def __init__(self, root_dir: str, transform=None, class_names: Optional[List[str]] = None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_names: List[str] = []

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {root_dir}")

        # Discover classes
        if class_names:
            self.class_names = class_names
        else:
            self.class_names = sorted([
                d.name for d in self.root_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ])

        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        # Collect all image paths
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            class_idx = self.class_to_idx[class_name]
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in extensions:
                    self.samples.append((img_path, class_idx))

        logger.info(f"Dataset: {len(self.samples)} images, {len(self.class_names)} classes")
        logger.info(f"Classes: {self.class_names}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to load {img_path}: {e}")
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_distribution(self) -> Dict[str, int]:
        """Count samples per class."""
        dist = {c: 0 for c in self.class_names}
        for _, label in self.samples:
            dist[self.class_names[label]] += 1
        return dist


class SyntheticMedicalDataset(Dataset):
    """
    Generates synthetic X-ray-like images for testing purposes.
    Useful when no real dataset is available.
    """

    def __init__(self, n_samples: int = 1000, img_size: int = 224,
                 num_classes: int = 2, transform=None):
        self.n_samples = n_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.transform = transform
        self.class_names = ["Normal", "Pneumonia"]

        # Pre-generate labels
        self.labels = [i % num_classes for i in range(n_samples)]
        random.shuffle(self.labels)

        logger.info(f"Synthetic dataset: {n_samples} samples, {img_size}x{img_size}px")

    def _generate_xray(self, label: int) -> Image.Image:
        """Generate a synthetic X-ray-like image."""
        size = self.img_size

        # Base: dark background (like X-ray)
        img = Image.new("RGB", (size, size), color=(15, 15, 20))
        draw = ImageDraw.Draw(img)

        # Draw rib-like structures
        cx, cy = size // 2, size // 2
        for i in range(4):
            y_offset = cy - 60 + i * 30
            draw.arc(
                [cx - 70 - i*5, y_offset - 20, cx + 70 + i*5, y_offset + 20],
                start=0, end=180,
                fill=(80 + i*10, 80 + i*10, 90 + i*10), width=3
            )
            draw.arc(
                [cx - 70 - i*5, y_offset - 20, cx + 70 + i*5, y_offset + 20],
                start=180, end=360,
                fill=(80 + i*10, 80 + i*10, 90 + i*10), width=3
            )

        # Draw lung regions
        lung_color = (50, 55, 60)
        draw.ellipse([cx - 90, cy - 80, cx - 10, cy + 60], fill=lung_color)
        draw.ellipse([cx + 10, cy - 80, cx + 90, cy + 60], fill=lung_color)

        # Heart region
        draw.ellipse([cx - 30, cy - 40, cx + 20, cy + 30], fill=(40, 38, 40))

        if label == 1:  # Pneumonia - add opacities
            n_opacities = random.randint(3, 8)
            for _ in range(n_opacities):
                ox = random.randint(cx - 90, cx + 90)
                oy = random.randint(cy - 80, cy + 60)
                radius = random.randint(8, 25)
                opacity_color = (
                    random.randint(100, 180),
                    random.randint(90, 160),
                    random.randint(80, 140)
                )
                draw.ellipse(
                    [ox - radius, oy - radius, ox + radius, oy + radius],
                    fill=opacity_color
                )

        # Apply blur for realistic effect
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

        # Add slight noise
        img_array = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, 5, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

        return img

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        label = self.labels[idx]
        image = self._generate_xray(label)

        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        return image, label


def create_synthetic_dataset(n_samples: int = 1000, img_size: int = 224) -> SyntheticMedicalDataset:
    """Convenience function to create a synthetic dataset with standard transforms."""
    _, val_tf = get_transforms(img_size)
    return SyntheticMedicalDataset(n_samples=n_samples, img_size=img_size, transform=val_tf)


def create_real_dataset(data_dir: str, split: str = "train",
                        img_size: int = 224) -> MedicalImageDataset:
    """Load real medical image dataset from directory."""
    train_tf, val_tf = get_transforms(img_size)
    transform = train_tf if split == "train" else val_tf
    return MedicalImageDataset(root_dir=data_dir, transform=transform)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test synthetic dataset
    ds = create_synthetic_dataset(n_samples=100)
    img, label = ds[0]
    print(f"Synthetic sample: image={img.shape}, label={label}")

    # Test transforms
    train_tf, val_tf = get_transforms(224)
    print(f"Train transforms: {len(train_tf.transforms)} steps")
    print(f"Val transforms: {len(val_tf.transforms)} steps")
