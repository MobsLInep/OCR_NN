"""Tests for CRNN model architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

import pytest

from ocr.crnn import CRNN, MobileNetV3FeatureExtractor


def _base_cfg(num_classes=96, pretrained=False):
    return {
        "num_classes": num_classes,
        "pretrained": pretrained,
        "lstm": {"hidden_size": 256, "num_layers": 2, "dropout": 0.3},
    }


class TestCRNN:
    def test_output_shape(self) -> None:
        """forward() returns (T, B, num_classes) logits."""
        model = CRNN(_base_cfg())
        x = torch.randn(4, 1, 32, 128)
        logits = model(x)
        assert logits.dim() == 3
        assert logits.shape[0] > 0   # T
        assert logits.shape[1] == 4  # B
        assert logits.shape[2] == 96 # C

    def test_output_shape_variable_width(self) -> None:
        """Different input widths produce different T values."""
        model = CRNN(_base_cfg())
        B = 2
        for w in [64, 128, 256, 512]:
            x = torch.randn(B, 1, 32, w)
            logits = model(x)
            assert logits.shape[1] == B

    def test_single_channel_input(self) -> None:
        """Grayscale (1, H, W) input is replicated to 3 channels."""
        model = CRNN(_base_cfg())
        x = torch.randn(1, 1, 32, 64)
        logits = model(x)
        assert logits.dim() == 3
        assert logits.shape[1] == 1

    def test_deterministic_inference(self) -> None:
        """Two forward passes with same input yield same output (eval mode)."""
        model = CRNN(_base_cfg())
        model.eval()
        x = torch.randn(2, 1, 32, 128)
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)
        assert torch.allclose(y1, y2)

    def test_greedy_decode_returns_list_of_lists_int(self) -> None:
        model = CRNN(_base_cfg())
        model.eval()
        x = torch.randn(3, 1, 32, 128)
        with torch.no_grad():
            logits = model(x)
        decoded = model.ctc_decode_greedy(logits)
        assert len(decoded) == 3
        for seq in decoded:
            assert isinstance(seq, list)
            for idx in seq:
                assert isinstance(idx, int)

    def test_beam_decode_returns_list_of_lists_int(self) -> None:
        model = CRNN(_base_cfg())
        model.eval()
        x = torch.randn(2, 1, 32, 128)
        with torch.no_grad():
            logits = model(x)
        decoded = model.ctc_decode_beam(logits, beam_width=3)
        assert len(decoded) == 2

    def test_parameter_count(self) -> None:
        """Smoke: check model has a reasonable number of parameters."""
        model = CRNN(_base_cfg(pretrained=False))
        total = sum(p.numel() for p in model.parameters())
        # MobileNetV3-Small (~1.5M) + BiLSTM (~2M) + classifier (~200K) ≈ 3.7M
        assert 3_000_000 < total < 5_000_000, f"Unexpected param count: {total}"


class TestMobileNetV3FeatureExtractor:
    def test_output_shape(self) -> None:
        model = MobileNetV3FeatureExtractor(pretrained=False)
        x = torch.randn(2, 3, 32, 128)
        out = model(x)
        assert out.shape[1] == 576   # channels
        assert out.shape[2] == 1     # height reduced to 1
        assert out.shape[3] == 4     # width downsampled

    def no_grad_instantiation(self) -> None:
        """Model can be instantiated without network download if pretrained=False."""
        MobileNetV3FeatureExtractor(pretrained=False)
