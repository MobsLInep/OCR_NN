#!/usr/bin/env python3
"""Predict text from a single image using a trained CRNN checkpoint.

Usage:
    python scripts/predict.py --checkpoint models/checkpoints/crnn_best.pt \\
                              --image path/to/word_image.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ocr.config import load_config
from ocr.crnn import CRNN
from ocr.datasets import LabelEncoder


def preprocess(image: np.ndarray, target_height: int = 32) -> torch.Tensor:
    """Preprocess a grayscale image into a model-ready tensor."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape[:2]
    aspect = w / max(h, 1)
    new_w = max(64, int(target_height * aspect))
    image = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return tensor


@torch.no_grad()
def predict(
    model: CRNN,
    encoder: LabelEncoder,
    image_path: str | Path,
    threshold: float = 0.5,
    beam_search: bool = False,
    beam_width: int = 5,
) -> str:
    """Return the decoded text string for *image_path*."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    tensor = preprocess(image)
    logits = model(tensor)  # (T, 1, C)

    if beam_search:
        seqs = model.ctc_decode_beam(logits, beam_width=beam_width)
    else:
        seqs = model.ctc_decode_greedy(logits)

    return encoder.decode_ctc(seqs[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR prediction from image")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--image", required=True, help="Path to word/line image")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--beam", action="store_true", help="Use beam search decoding")
    parser.add_argument("--beam-width", type=int, default=5, help="Beam width (default 5)")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    charset = state.get("charset", "")
    num_classes = state.get("num_classes", len(charset) + 1)

    model_cfg = cfg["model"]
    model_cfg["num_classes"] = num_classes
    model = CRNN(model_cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    encoder = LabelEncoder(charset)

    text = predict(
        model, encoder,
        args.image,
        beam_search=args.beam,
        beam_width=args.beam_width,
    )
    print(f"{Path(args.image).name}: {text}")


if __name__ == "__main__":
    main()
