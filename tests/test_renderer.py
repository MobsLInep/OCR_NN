"""Tests for PDF renderer and image processing functions."""

from __future__ import annotations

from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest

from ocr.renderer import (
    PdfRenderer,
    RenderResult,
    binarize_otsu,
    compute_skew_angle,
    deskew,
    segment_lines,
    segment_words_in_line,
)


# ---------------------------------------------------------------------------
# Binarization
# ---------------------------------------------------------------------------

class TestBinarize:
    def test_output_is_uint8(self) -> None:
        img = np.random.randint(0, 256, (100, 200), dtype=np.uint8)
        result = binarize_otsu(img)
        assert result.dtype == np.uint8

    def test_output_is_binary(self) -> None:
        img = np.random.randint(0, 256, (100, 200), dtype=np.uint8)
        result = binarize_otsu(img)
        unique = np.unique(result)
        assert len(unique) == 2
        assert set(unique.tolist()) == {0, 255}


# ---------------------------------------------------------------------------
# Deskew
# ---------------------------------------------------------------------------

class TestDeskew:
    def test_zero_angle_returns_unchanged(self) -> None:
        img = np.random.randint(0, 256, (100, 200), dtype=np.uint8)
        result = deskew(img, 0.0)
        assert np.array_equal(result, img)

    def test_small_angle_returns_unchanged(self) -> None:
        img = np.random.randint(0, 256, (100, 200), dtype=np.uint8)
        result = deskew(img, 0.05)
        assert np.array_equal(result, img)


# ---------------------------------------------------------------------------
# Line segmentation
# ---------------------------------------------------------------------------

class TestSegmentLines:
    def test_returns_empty_on_blank_image(self) -> None:
        blank = np.ones((200, 400), dtype=np.uint8) * 255  # all white
        lines = segment_lines(blank)
        assert lines == []

    def test_detects_horizontal_band(self) -> None:
        img = np.full((200, 400), 255, dtype=np.uint8)  # white background
        # Draw black "text" band
        img[50:70, 20:380] = 0
        lines = segment_lines(img, min_line_height=5)
        assert len(lines) >= 1


# ---------------------------------------------------------------------------
# Full renderer
# ---------------------------------------------------------------------------

class TestPdfRenderer:
    @pytest.fixture()
    def renderer(self) -> PdfRenderer:
        cfg = {
            "dpi": 150,
            "grayscale": True,
            "format": "png",
            "preprocess": {
                "binarize": True,
                "deskew": True,
                "min_line_height": 10,
                "min_word_width": 4,
            },
            "crops": {
                "save_lines": True,
                "save_words": True,
                "padding_px": 2,
            },
        }
        return PdfRenderer(cfg)

    @pytest.fixture()
    def sample_pdf(self, tmp_path: Path) -> Path:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Hello World, this is a test document.", fontsize=24)
        page.insert_text((72, 200), "Second line with more text content here.", fontsize=24)
        pdf_path = tmp_path / "test.pdf"
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path

    def test_render_pdf_returns_result(self, renderer: PdfRenderer, sample_pdf: Path) -> None:
        result = renderer.render_pdf(sample_pdf)
        assert isinstance(result, RenderResult)
        assert len(result.page_images) == 1
        assert len(result.page_numbers) == 1

    def test_page_image_is_grayscale(self, renderer: PdfRenderer, sample_pdf: Path) -> None:
        result = renderer.render_pdf(sample_pdf)
        img = result.page_images[0]
        assert img.ndim == 2  # single channel

    def test_save_crops_writes_files(
        self, renderer: PdfRenderer, sample_pdf: Path, tmp_path: Path
    ) -> None:
        result = renderer.render_pdf(sample_pdf)
        out_dir = tmp_path / "crops"
        renderer.save_crops(result, out_dir, prefix="test")
        files = list(out_dir.glob("*.png"))
        assert len(files) > 0
