"""Dataset classes for SynthText, IIIT5K, and the CRNN PyTorch Dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from torchvision.transforms import functional as TF

from ocr.config import augmentation_cfg, dataset_cfg


# ---------------------------------------------------------------------------
# Annotation readers
# ---------------------------------------------------------------------------

def load_synthtext_annotations(
    synthtext_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Return (image_paths, labels) from SynthText dataset.

    SynthText stores annotations in a .mat file; for this loader we also
    support a pre-exported JSON at ``{synthtext_dir}/annotations.json``
    with simple ``{"path": ..., "text": ...}`` entries.
    """
    ann_path = Path(synthtext_dir) / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"Expected SynthText annotations at {ann_path}. "
            "Export from the .mat file first (see scripts/export_synthtext.py)."
        )

    with open(ann_path) as f:
        records = json.load(f)

    base = Path(synthtext_dir)
    paths = [str(base / r["path"]) for r in records]
    labels = [r["text"] for r in records]
    return paths, labels


def load_iiit5k_annotations(
    iiit5k_dir: str | Path,
    split: str = "train",
) -> tuple[list[str], list[str]]:
    """Return (image_paths, labels) from the IIIT5K dataset.

    Expects the standard layout:
        {iiit5k_dir}/train/ or test/
        {iiit5k_dir}/train.txt or test.txt
    where each line is: ``image_path label``
    """
    ann_file = Path(iiit5k_dir) / f"{split}.txt"
    if not ann_file.exists():
        raise FileNotFoundError(
            f"Expected IIIT5K annotations at {ann_file}."
        )

    paths: list[str] = []
    labels: list[str] = []
    base = Path(iiit5k_dir) / split

    with open(ann_file) as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            img_path, label = parts
            p = base / img_path
            if p.exists():
                paths.append(str(p))
                labels.append(label)

    return paths, labels


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

class LabelEncoder:
    """Encode/decode strings ↔ integer sequences for CTC training."""

    def __init__(self, charset: str) -> None:
        # 0 is reserved for CTC blank
        self.char_to_idx: dict[str, int] = {ch: i + 1 for i, ch in enumerate(charset)}
        self.idx_to_char: dict[int, str] = {v: k for k, v in self.char_to_idx.items()}
        self.blank_idx = 0
        self.num_classes = len(charset) + 1  # + blank

    def encode(self, text: str) -> list[int]:
        return [self.char_to_idx.get(ch, self.blank_idx) for ch in text]

    def decode(self, indices: list[int]) -> str:
        return "".join(self.idx_to_char.get(i, "") for i in indices)

    def decode_ctc(self, indices: list[int]) -> str:
        """CTC decode: collapse repeats and remove blanks."""
        filtered: list[int] = []
        for i in indices:
            if i != self.blank_idx:
                if not filtered or i != filtered[-1]:
                    filtered.append(i)
        return self.decode(filtered)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

class TextImageAugment:
    """Stochastic augmentations for text-line images.

    Operates on uint8 numpy arrays (single or multi-channel).
    All parameters come from the augmentation config.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled = cfg.get("enabled", True)
        if not self.enabled:
            return

        # Noise
        ns = cfg.get("random_noise", {})
        self.noise_enabled = ns.get("enabled", True)
        self.noise_std = tuple(ns.get("std_range", [0.01, 0.08]))

        # Blur
        bs = cfg.get("random_blur", {})
        self.blur_enabled = bs.get("enabled", True)
        self.blur_kernel = tuple(bs.get("kernel_range", [3, 7]))
        self.blur_prob = bs.get("prob", 0.3)

        # Brightness
        bj = cfg.get("brightness_jitter", {})
        self.brightness_enabled = bj.get("enabled", True)
        self.brightness_range = tuple(bj.get("factor_range", [0.5, 1.5]))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return image

        image = image.astype(np.float32)

        if self.noise_enabled:
            std = np.random.uniform(*self.noise_std)
            noise = np.random.randn(*image.shape).astype(np.float32) * std * 255.0
            image = image + noise

        if self.blur_enabled and np.random.rand() < self.blur_prob:
            k = np.random.choice(range(self.blur_kernel[0], self.blur_kernel[1] + 1, 2))
            image = cv2.GaussianBlur(image, (k, k), 0)

        if self.brightness_enabled:
            factor = np.random.uniform(*self.brightness_range)
            image = image * factor

        image = np.clip(image, 0, 255).astype(np.uint8)
        return image


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class OCRDataset(TorchDataset):
    """Generic OCR dataset for PyTorch.

    Parameters
    ----------
    image_paths : list[str]
        Paths to image files (can be preprocessed line/word crops).
    labels : list[str]
        Ground-truth text for each image.
    encoder : LabelEncoder
        Character ↔ index encoder.
    target_height : int
        Height to resize all images (standard 32 for CRNN).
    min_width : int
        Minimum width after resize.
    max_width : int
        Maximum width after resize (longer labels get wider images).
    transform : callable, optional
        Additional torchvision-style transforms applied after resize.
    training : bool
        Whether to apply stochastic augmentation.
    augmentor : TextImageAugment, optional
        The augmentor instance.  Created automatically if *training* is True.
    """

    def __init__(
        self,
        image_paths: list[str],
        labels: list[str],
        encoder: LabelEncoder,
        target_height: int = 32,
        min_width: int = 64,
        max_width: int = 512,
        transform: Callable | None = None,
        training: bool = True,
        augmentor: TextImageAugment | None = None,
    ) -> None:
        assert len(image_paths) == len(labels), "paths and labels must match"
        self.image_paths = image_paths
        self.labels = labels
        self.encoder = encoder
        self.target_h = target_height
        self.min_w = min_width
        self.max_w = max_width
        self.transform = transform
        self.training = training
        self.augmentor = augmentor or TextImageAugment(augmentation_cfg())

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        # Augmentation (before resize, on raw image)
        if self.training:
            image = self.augmentor(image)

        # Resize: keep aspect ratio, height → target_h
        h_orig, w_orig = image.shape[:2]
        aspect = w_orig / max(h_orig, 1)
        new_w = max(self.min_w, min(self.max_w, int(self.target_h * aspect)))
        image = cv2.resize(image, (new_w, self.target_h), interpolation=cv2.INTER_LINEAR)

        # Normalise to [0, 1]
        image = image.astype(np.float32) / 255.0

        # (H, W) → (1, H, W)
        if image.ndim == 2:
            image = np.expand_dims(image, 0)

        label_encoded = self.encoder.encode(label)

        # Additional torchvision transforms
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image)

        return {
            "image": image,
            "label_encoded": torch.tensor(label_encoded, dtype=torch.long),
            "label_text": label,
            "label_length": len(label_encoded),
            "image_width": new_w,
        }


# ---------------------------------------------------------------------------
# Factory: build from external datasets
# ---------------------------------------------------------------------------

def build_synthtext_dataset(
    synthtext_dir: str,
    encoder: LabelEncoder,
    training: bool = True,
    **dataset_kwargs: Any,
) -> OCRDataset:
    paths, labels = load_synthtext_annotations(synthtext_dir)
    return OCRDataset(paths, labels, encoder, training=training, **dataset_kwargs)


def build_iiit5k_dataset(
    iiit5k_dir: str,
    encoder: LabelEncoder,
    split: str = "train",
    training: bool = True,
    **dataset_kwargs: Any,
) -> OCRDataset:
    paths, labels = load_iiit5k_annotations(iiit5k_dir, split=split)
    return OCRDataset(paths, labels, encoder, training=training, **dataset_kwargs)


def build_combined_dataset(
    encoder: LabelEncoder,
    synthtext_dir: str | None = None,
    iiit5k_dir: str | None = None,
    training: bool = True,
    **dataset_kwargs: Any,
) -> OCRDataset:
    """Merge SynthText and IIIT5K into a single OCRDataset."""
    all_paths: list[str] = []
    all_labels: list[str] = []

    if synthtext_dir:
        p, l = load_synthtext_annotations(synthtext_dir)
        all_paths.extend(p)
        all_labels.extend(l)

    if iiit5k_dir:
        p, l = load_iiit5k_annotations(iiit5k_dir)
        all_paths.extend(p)
        all_labels.extend(l)

    return OCRDataset(all_paths, all_labels, encoder, training=training, **dataset_kwargs)
