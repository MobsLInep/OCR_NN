"""Shared test fixtures for OCR dataset tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr.datasets import LabelEncoder, OCRDataset, TextImageAugment


_TEST_AUGMENTOR_CFG = {
    "enabled": True,
    "random_noise": {"enabled": True, "std_range": [0.01, 0.05]},
    "random_blur": {"enabled": True, "kernel_range": [3, 3], "prob": 0.3},
    "brightness_jitter": {"enabled": True, "factor_range": [0.8, 1.2]},
    "random_erasing": {"enabled": False},
}

_NO_AUGMENTOR_CFG = {"enabled": False}


@pytest.fixture()
def test_augmentor() -> TextImageAugment:
    return TextImageAugment(_TEST_AUGMENTOR_CFG)


@pytest.fixture()
def no_augmentor() -> TextImageAugment:
    return TextImageAugment(_NO_AUGMENTOR_CFG)


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary directory with fake images and annotations."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    char_pool = "abcdefghijklmnopqrstuvwxyz "
    n = 20
    image_paths: list[str] = []
    labels: list[str] = []

    for i in range(n):
        img = np.random.randint(200, 256, size=(64, 256), dtype=np.uint8)
        path = img_dir / f"sample_{i:04d}.png"
        cv2.imwrite(str(path), img)
        image_paths.append(str(path))
        length = np.random.randint(3, 12)
        label = "".join(np.random.choice(list(char_pool)) for _ in range(length))
        labels.append(label)

    records = [{"path": f"images/sample_{i:04d}.png", "text": labels[i]} for i in range(n)]
    with open(tmp_path / "annotations.json", "w") as f:
        json.dump(records, f)

    with open(tmp_path / "train.txt", "w") as f:
        for i in range(n):
            f.write(f"sample_{i:04d}.png {labels[i]}\n")

    meta = {"image_paths": image_paths, "labels": labels}
    with open(tmp_path / "meta.json", "w") as f:
        json.dump(meta, f)

    return tmp_path


@pytest.fixture()
def encoder() -> LabelEncoder:
    charset = "abcdefghijklmnopqrstuvwxyz "
    return LabelEncoder(charset)


@pytest.fixture()
def fake_dataset(tmp_data_dir: Path, encoder: LabelEncoder, test_augmentor: TextImageAugment) -> OCRDataset:
    with open(tmp_data_dir / "meta.json") as f:
        meta = json.load(f)
    return OCRDataset(
        image_paths=meta["image_paths"],
        labels=meta["labels"],
        encoder=encoder,
        target_height=32,
        min_width=64,
        max_width=512,
        training=True,
        augmentor=test_augmentor,
    )
