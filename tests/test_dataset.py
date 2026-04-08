"""Tests for OCRDataset, LabelEncoder, TextImageAugment."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from ocr.datasets import LabelEncoder, OCRDataset, TextImageAugment


# ---------------------------------------------------------------------------
# LabelEncoder
# ---------------------------------------------------------------------------

class TestLabelEncoder:
    def test_encode_returns_correct_indices(self, encoder: LabelEncoder) -> None:
        result = encoder.encode("ab")
        # charset = "abcdefghijklmnopqrstuvwxyz ", so a→1, b→2
        assert result == [1, 2]

    def test_unknown_char_maps_to_blank(self, encoder: LabelEncoder) -> None:
        result = encoder.encode("a@b")
        # "@" is not in charset → blank (0)
        assert 0 in result

    def test_decode_roundtrip(self, encoder: LabelEncoder) -> None:
        text = "hello world"
        encoded = encoder.encode(text)
        decoded = encoder.decode(encoded)
        assert decoded == text

    def test_num_classes(self, encoder: LabelEncoder) -> None:
        # charset has 27 chars, +1 for blank
        assert encoder.num_classes == 28

    def test_ctc_decode_collapses_repeats(self, encoder: LabelEncoder) -> None:
        # Simulating CTC output with repeats: h h e l l l o → hello
        indices = [8, 8, 5, 12, 12, 12, 15]  # h=8, e=5, l=12, o=15
        result = encoder.decode_ctc(indices)
        assert result == "helo"

    def test_ctc_decode_removes_blanks(self, encoder: LabelEncoder) -> None:
        indices = [8, 0, 8, 5, 0, 0, 12]
        result = encoder.decode_ctc(indices)
        assert result == "hel"


# ---------------------------------------------------------------------------
# TextImageAugment
# ---------------------------------------------------------------------------

class TestTextImageAugment:
    def test_noise_changes_image(self) -> None:
        cfg = {
            "enabled": True,
            "random_noise": {"enabled": True, "std_range": [0.1, 0.2]},
            "random_blur": {"enabled": False},
            "brightness_jitter": {"enabled": False},
            "random_erasing": {"enabled": False},
        }
        augment = TextImageAugment(cfg)
        img = np.full((64, 256), 128, dtype=np.uint8)
        result = augment(img)
        # Noise should make some values differ
        assert not np.array_equal(result, img)

    def test_blur_changes_image(self) -> None:
        cfg = {
            "enabled": True,
            "random_noise": {"enabled": False},
            "random_blur": {"enabled": True, "kernel_range": [5, 5], "prob": 1.0},
            "brightness_jitter": {"enabled": False},
            "random_erasing": {"enabled": False},
        }
        augment = TextImageAugment(cfg)
        img = np.random.randint(0, 256, size=(64, 256), dtype=np.uint8)
        result = augment(img)
        # Blur should change pixel values (probability 1.0 here)
        assert not np.array_equal(result, img)

    def test_brightness_scales_values(self) -> None:
        cfg = {
            "enabled": True,
            "random_noise": {"enabled": False},
            "random_blur": {"enabled": False},
            "brightness_jitter": {"enabled": True, "factor_range": [0.2, 0.2]},
            "random_erasing": {"enabled": False},
        }
        augment = TextImageAugment(cfg)
        img = np.full((64, 256), 200, dtype=np.uint8)
        result = augment(img)
        # 200 * 0.2 = 40, should be significantly less than original
        assert np.mean(result) < 100

    def test_disabled_augmentor_returns_image_unchanged(self) -> None:
        cfg = {"enabled": False}
        augment = TextImageAugment(cfg)
        img = np.full((64, 256), 128, dtype=np.uint8)
        result = augment(img)
        assert np.array_equal(result, img)

    def test_output_dtype_is_uint8(self) -> None:
        cfg = {
            "enabled": True,
            "random_noise": {"enabled": True, "std_range": [0.01, 0.08]},
            "random_blur": {"enabled": False},
            "brightness_jitter": {"enabled": False},
            "random_erasing": {"enabled": False},
        }
        augment = TextImageAugment(cfg)
        img = np.random.randint(0, 256, size=(64, 256), dtype=np.uint8)
        result = augment(img)
        assert result.dtype == np.uint8


# ---------------------------------------------------------------------------
# OCRDataset
# ---------------------------------------------------------------------------

class TestOCRDataset:
    def test_length_matches_paths(self, fake_dataset: OCRDataset) -> None:
        assert len(fake_dataset) == 20

    def test_item_returns_required_keys(self, fake_dataset: OCRDataset) -> None:
        item = fake_dataset[0]
        for key in ("image", "label_encoded", "label_text", "label_length", "image_width"):
            assert key in item, f"Missing key: {key}"

    def test_image_shape_has_correct_dims(self, fake_dataset: OCRDataset) -> None:
        item = fake_dataset[0]
        img = item["image"]
        assert img.dim() == 3  # (C, H, W)
        if isinstance(img, torch.Tensor):
            assert img.shape[1] == 32  # target_height

    def test_image_is_normalised_to_01(self, fake_dataset: OCRDataset) -> None:
        item = fake_dataset[0]
        img = item["image"]
        assert img.min() >= 0.0
        assert img.max() <= 1.0

    def test_label_matches_original_text(self, fake_dataset: OCRDataset) -> None:
        item = fake_dataset[0]
        assert item["label_text"] == fake_dataset.labels[0]

    def test_label_length_is_correct(self, fake_dataset: OCRDataset) -> None:
        item = fake_dataset[0]
        rendered = fake_dataset.encoder.decode_ctc(
            item["label_encoded"].tolist(),
        )
        # Should match original label (allowing for unknown-char mapping)
        original = fake_dataset.labels[0]
        assert len(rendered.replace(" ", "")) <= len(original)

    def test_missing_image_raises(self, encoder: LabelEncoder, tmp_path: Path, no_augmentor: TextImageAugment) -> None:
        ds = OCRDataset(
            image_paths=[str(tmp_path / "nonexistent.png")],
            labels=["foo"],
            encoder=encoder,
            training=False,
            augmentor=no_augmentor,
        )
        with pytest.raises(FileNotFoundError):
            ds[0]

    def test_augmentation_is_applied_in_training_mode(
        self, tmp_data_dir: Path, encoder: LabelEncoder, test_augmentor: TextImageAugment
    ) -> None:
        with open(tmp_data_dir / "meta.json") as f:
            meta = json.load(f)
        ds_train = OCRDataset(
            image_paths=meta["image_paths"],
            labels=meta["labels"],
            encoder=encoder,
            training=True,
            augmentor=test_augmentor,
        )
        ds_eval = OCRDataset(
            image_paths=meta["image_paths"],
            labels=meta["labels"],
            encoder=encoder,
            training=False,
        )
        # In training mode, augmentation adds noise so images should differ
        item_train = ds_train[0]["image"]
        item_eval = ds_eval[0]["image"]
        # Multiple training calls should produce different results (due to noise)
        item_train_2 = ds_train[0]["image"]
        assert not torch.allclose(item_train, item_train_2, atol=1e-3)
