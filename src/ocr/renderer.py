"""PDF-to-image pipeline: render, binarize, deskew, crop lines/words.

Public API
----------
PdfRenderer  – main class, call :meth:`render_pdf` to process a PDF.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import fitz  # PyMuPDF
import numpy as np


# ---------------------------------------------------------------------------
# Helpers – image processing primitives
# ---------------------------------------------------------------------------

def binarize_otsu(image: np.ndarray) -> np.ndarray:
    """Otsu thresholding → binary (0/255) uint8 image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def compute_skew_angle(binary: np.ndarray) -> float:
    """Return the dominant skew angle in degrees via Hough line detection."""
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=100, maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(angle)

    # Filter near-horizontal angles (text lines are roughly horizontal)
    angles = [a for a in angles if abs(a) < 45]
    if not angles:
        return 0.0

    return float(np.median(angles))


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate *image* by *angle* degrees to correct skew."""
    if abs(angle) < 0.1:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    rotated = cv2.warpAffine(
        image, M, (new_w, new_h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


# ---------------------------------------------------------------------------
# Line / word segmentation
# ---------------------------------------------------------------------------

def segment_lines(binary: np.ndarray, min_line_height: int = 10) -> list[tuple[int, int, int, int]]:
    """Horizontal projection profile to find text line bounding boxes.

    Returns list of (x, y, w, h) in image coordinates.
    """
    h, w = binary.shape
    # Invert so text pixels are non-zero for projection
    inverted = cv2.bitwise_not(binary)
    projection = np.sum(inverted > 0, axis=1)

    # Simple threshold: row is "text" if > 5% of columns are set
    threshold = max(1, w * 0.05)
    in_text = projection > threshold

    line_boxes: list[tuple[int, int, int, int]] = []
    in_line = False
    start_y = 0

    for y in range(h):
        if in_text[y] and not in_line:
            start_y = y
            in_line = True
        elif not in_text[y] and in_line:
            line_h = y - start_y
            if line_h >= min_line_height:
                # Find horizontal extent for this line
                line_row = inverted[start_y:y, :]
                cols = np.any(line_row > 0, axis=0)
                if np.any(cols):
                    x_start = int(np.argmax(cols))
                    x_end = int(len(cols) - np.argmax(cols[::-1]))
                    line_boxes.append((x_start, start_y, x_end - x_start, line_h))
            in_line = False

    return line_boxes


def segment_words_in_line(
    binary: np.ndarray,
    line_box: tuple[int, int, int, int],
    min_word_width: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Vertical projection within a line to split into word boxes."""
    x, y, w, h = line_box
    line_region = binary[y:y + h, x:x + w]
    inverted = cv2.bitwise_not(line_region)

    projection = np.sum(inverted > 0, axis=0)
    threshold = max(1, w * 0.02)

    in_text = projection > threshold
    word_boxes: list[tuple[int, int, int, int]] = []
    in_word = False
    start_x = 0

    for xi in range(w):
        if in_text[xi] and not in_word:
            start_x = xi
            in_word = True
        elif not in_text[xi] and in_word:
            word_w = xi - start_x
            if word_w >= min_word_width:
                word_boxes.append((x + start_x, y, word_w, h))
            in_word = False

    return word_boxes


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------

@dataclass
class RenderResult:
    """Aggregated output of processing one PDF."""
    page_images: list[np.ndarray] = field(default_factory=list)
    line_crops: list[np.ndarray] = field(default_factory=list)
    line_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    word_crops: list[np.ndarray] = field(default_factory=list)
    word_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)


class PdfRenderer:
    """Configurable PDF → preprocessed image pipeline.

    Parameters
    ----------
    cfg : dict
        The ``renderer`` section from config.yaml.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.dpi = cfg.get("dpi", 150)
        self.grayscale = cfg.get("grayscale", True)
        self.fmt = cfg.get("format", "png")

        pp = cfg.get("preprocess", {})
        self.do_binarize = pp.get("binarize", True)
        self.do_deskew = pp.get("deskew", True)
        self.min_line_height = pp.get("min_line_height", 10)
        self.min_word_width = pp.get("min_word_width", 4)

        cp = cfg.get("crops", {})
        self.save_lines = cp.get("save_lines", True)
        self.save_words = cp.get("save_words", True)
        self.padding = cp.get("padding_px", 2)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def render_pdf(self, pdf_path: str | Path) -> RenderResult:
        """Process every page of *pdf_path* and return aggregated results."""
        pdf_path = Path(pdf_path)
        doc = fitz.open(str(pdf_path))
        result = RenderResult()

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            # Render raw page
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            if self.grayscale:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            result.page_images.append(img)
            result.page_numbers.append(page_idx + 1)

            # Preprocess
            processed = self._preprocess(img.copy())

            # Segment
            line_boxes = segment_lines(processed, self.min_line_height)
            word_boxes_flat: list[tuple[int, int, int, int]] = []
            all_line_crops: list[np.ndarray] = []
            all_word_crops: list[np.ndarray] = []

            for lb in line_boxes:
                if self.save_lines:
                    crop = self._safe_crop(processed, lb)
                    if crop is not None:
                        all_line_crops.append(crop)
                        result.line_boxes.append(lb)

                if self.save_words:
                    words = segment_words_in_line(processed, lb, self.min_word_width)
                    word_boxes_flat.extend(words)
                    for wb in words:
                        wc = self._safe_crop(processed, wb)
                        if wc is not None:
                            all_word_crops.append(wc)

            result.line_crops.extend(all_line_crops)
            result.word_crops.extend(all_word_crops)
            result.word_boxes.extend(word_boxes_flat)

        doc.close()
        return result

    def save_crops(
        self,
        result: RenderResult,
        output_dir: str | Path,
        prefix: str = "page",
    ) -> None:
        """Write all cropped lines and words to *output_dir* as PNGs."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for i, crop in enumerate(result.line_crops):
            cv2.imwrite(
                str(out / f"{prefix}_line_{i:06d}.png"), crop,
            )
        for i, crop in enumerate(result.word_crops):
            cv2.imwrite(
                str(out / f"{prefix}_word_{i:06d}.png"), crop,
            )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        if self.do_binarize:
            img = binarize_otsu(img)
        if self.do_deskew:
            angle = compute_skew_angle(img)
            img = deskew(img, angle)
        return img

    def _safe_crop(
        self, image: np.ndarray, box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        x, y, w, h = box
        h_img, w_img = image.shape[:2]
        pad = self.padding
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop
