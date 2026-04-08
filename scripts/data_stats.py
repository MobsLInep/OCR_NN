#!/usr/bin/env python3
"""Dataset statistics: label distribution, image dimensions, label length histogram.

Usage:
    python scripts/data_stats.py [--config path/to/config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# Add src to path so `ocr` package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ocr.config import dataset_cfg, load_config
from ocr.datasets import (
    OCRDataset, LabelEncoder, TextImageAugment,
    build_combined_dataset,
)
from ocr.renderer import PdfRenderer


def analyse_dataset(ds: OCRDataset, name: str = "dataset") -> None:
    """Print summary statistics for an OCRDataset."""
    print(f"\n{'=' * 60}")
    print(f"  Statistics: {name}")
    print(f"{'=' * 60}")
    print(f"  Total samples: {len(ds)}")

    # Label length distribution
    label_lengths = [len(lbl) for lbl in ds.labels]
    print(f"\n  Label length:")
    print(f"    min:    {min(label_lengths)}")
    print(f"    max:    {max(label_lengths)}")
    print(f"    mean:   {np.mean(label_lengths):.1f}")
    print(f"    median: {np.median(label_lengths):.1f}")

    # Label length histogram (bins of 5)
    print(f"\n  Label length histogram:")
    counts, bins = np.histogram(label_lengths, bins=range(0, max(label_lengths) + 6, 5))
    for i in range(len(counts)):
        bar = "#" * int(counts[i] / max(counts) * 40) if max(counts) > 0 else ""
        print(f"    [{bins[i]:3d}-{bins[i+1]-1:3d}] {int(counts[i]):6d} {bar}")

    # Character distribution
    all_chars = "".join(ds.labels)
    char_counts = Counter(all_chars)
    total_chars = len(all_chars)
    print(f"\n  Top 20 characters (out of {len(char_counts)} unique):")
    for ch, cnt in char_counts.most_common(20):
        display = repr(ch)
        pct = cnt / total_chars * 100
        print(f"    {display:>6s}  {cnt:8d}  ({pct:5.2f}%)")

    # Image dimension stats (sample from disk)
    image_sizes = []
    valid_count = 0
    error_count = 0
    sample_size = min(5000, len(ds.image_paths))
    import cv2
    for i in range(sample_size):
        try:
            img = cv2.imread(ds.image_paths[i], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                image_sizes.append(img.shape[:2][::-1])  # (w, h)
                valid_count += 1
            else:
                error_count += 1
        except Exception:
            error_count += 1

    if image_sizes:
        widths = [s[0] for s in image_sizes]
        heights = [s[1] for s in image_sizes]
        print(f"\n  Image dimensions (sampled {valid_count} images, {error_count} errors):")
        print(f"    Width  – min: {min(widths):4d}  max: {max(widths):4d}  mean: {np.mean(widths):.1f}")
        print(f"    Height – min: {min(heights):4d}  max: {max(heights):4d}  mean: {np.mean(heights):.1f}")
    else:
        print(f"\n  Image dimensions: could not read any images from disk")

    print()


def analyse_renderer_stats(renderer: PdfRenderer, pdf_path: str) -> None:
    """Print statistics from processing a single PDF."""
    result = renderer.render_pdf(pdf_path)
    print(f"\n  PDF: {pdf_path}")
    print(f"    Pages processed : {len(result.page_images)}")
    print(f"    Line crops      : {len(result.line_crops)}")
    print(f"    Word crops      : {len(result.word_crops)}")

    import cv2
    if result.line_crops:
        line_sizes = [img.shape[:2][::-1] for img in result.line_crops]  # (w, h)
        widths = [s[0] for s in line_sizes]
        heights = [s[1] for s in line_sizes]
        print(f"    Line dims – W: min={min(widths)} max={max(widths)} mean={np.mean(widths):.1f}")
        print(f"              H: min={min(heights)} max={max(heights)} mean={np.mean(heights):.1f}")

    if result.word_crops:
        word_sizes = [img.shape[:2][::-1] for img in result.word_crops]
        widths = [s[0] for s in word_sizes]
        heights = [s[1] for s in word_sizes]
        print(f"    Word dims – W: min={min(widths)} max={max(widths)} mean={np.mean(widths):.1f}")
        print(f"              H: min={min(heights)} max={max(heights)} mean={np.mean(heights):.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR dataset statistics")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--pdf", default=None, help="Process a single PDF for render stats")
    args = parser.parse_args()

    if args.config:
        load_config(args.config)
        # Reload after override
        dataset = dataset_cfg()
    else:
        dataset = dataset_cfg()

    charset = dataset["charset"]
    encoder = LabelEncoder(charset)

    # Build dataset from configured sources
    synth_dir = dataset.get("synthtext_dir")
    iiit5k_dir = dataset.get("iiit5k_dir")

    try:
        combined = build_combined_dataset(
            encoder,
            synthtext_dir=synth_dir if dataset.get("use_synthtext") else None,
            iiit5k_dir=iiit5k_dir if dataset.get("use_iiit5k") else None,
            training=False,
        )
        analyse_dataset(combined, "SynthText + IIIT5K (combined)")
    except FileNotFoundError as e:
        print(f"\n  Could not load dataset: {e}")
        print("  Adjust config.yaml data paths or run with --pdf only.")

    # Optional PDF render stats
    if args.pdf:
        cfg = load_config()
        renderer = PdfRenderer(cfg["renderer"])
        analyse_renderer_stats(renderer, args.pdf)


if __name__ == "__main__":
    main()
