"""Collation utilities for variable-width OCR batches."""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence


def ocr_collate_fn(batch: list[dict]) -> dict:
    """Pad variable-width images and variable-length labels within a batch.

    Returns
    -------
    dict with keys:
        images       : (B, 1, H, W_max) padded
        labels       : (B, L_max) padded with 0 (blank)
        label_lengths: (B,) true label lengths
        label_texts  : list[str] original strings
    """
    images = [item["image"] for item in batch]
    label_encoded = [item["label_encoded"] for item in batch]
    label_texts = [item["label_text"] for item in batch]

    # Pad images to (B, C, H, W_max) — pad last dim
    max_w = max(img.shape[-1] for img in images)
    padded_images = []
    for img in images:
        pad_amt = max_w - img.shape[-1]
        if pad_amt > 0:
            img = torch.nn.functional.pad(img, (0, pad_amt), value=0)
        padded_images.append(img)
    images_tensor = torch.stack(padded_images)

    # Pad labels (0 = blank token)
    labels_padded = pad_sequence(
        label_encoded, batch_first=True, padding_value=0
    )
    label_lengths = torch.tensor([len(l) for l in label_encoded], dtype=torch.long)

    return {
        "images": images_tensor,
        "labels": labels_padded,
        "label_lengths": label_lengths,
        "label_texts": label_texts,
    }
