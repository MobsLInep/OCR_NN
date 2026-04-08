#!/usr/bin/env python3
"""Evaluate a trained CRNN model: CER and WER with greedy + beam search.

Usage:
    python scripts/evaluate.py --checkpoint models/checkpoints/crnn_best.pt \\
                               [--config path/to/config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ocr.collate import ocr_collate_fn
from ocr.config import load_config
from ocr.crnn import CRNN
from ocr.datasets import LabelEncoder, build_combined_dataset, dataset_cfg


def levenshtein(a: str, b: str) -> int:
    """Minimum edit distance between strings a and b."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = tmp
    return dp[-1]


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """Character Error Rate: total edit distance / total reference chars."""
    total_ed = sum(levenshtein(p, r) for p, r in zip(predictions, references))
    total_chars = sum(len(r) for r in references)
    return total_ed / max(total_chars, 1)


def compute_wer(predictions: list[str], references: list[str]) -> float:
    """Word Error Rate: treat space-separated tokens as words, then Levenshtein."""
    total_ed = sum(
        levenshtein(p.split(), r.split())
        for p, r in zip(predictions, references)
    )
    total_words = sum(len(r.split()) for r in references)
    return total_ed / max(total_words, 1)


@torch.no_grad()
def evaluate(
    model: CRNN,
    loader: DataLoader,
    encoder: LabelEncoder,
    device: torch.device,
    beam_width: int = 5,
) -> dict:
    """Run full evaluation.

    Returns dict with greedy_cer, beam_cer, greedy_wer, beam_wer.
    """
    model.eval()

    all_greedy_preds: list[str] = []
    all_beam_preds: list[str] = []
    all_refs: list[str] = []

    for batch in loader:
        images = batch["images"].to(device)
        logits = model(images)  # (T, B, C)

        # Greedy decode
        greedy_seqs = model.ctc_decode_greedy(logits)
        greedy_preds = [encoder.decode_ctc(s) for s in greedy_seqs]

        # Beam decode
        beam_seqs = model.ctc_decode_beam(logits, beam_width=beam_width)
        beam_preds = [encoder.decode_ctc(s) for s in beam_seqs]

        all_greedy_preds.extend(greedy_preds)
        all_beam_preds.extend(beam_preds)
        all_refs.extend(batch["label_texts"])

    results = {
        "greedy_cer": compute_cer(all_greedy_preds, all_refs),
        "greedy_wer": compute_wer(all_greedy_preds, all_refs),
        "beam_cer": compute_cer(all_beam_preds, all_refs),
        "beam_wer": compute_wer(all_beam_preds, all_refs),
        "n_samples": len(all_refs),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CRNN")
    parser.add_argument("checkpoint", type=str, help="Path to .pt checkpoint")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    data_cfg = cfg["dataset"]
    eval_cfg = cfg.get("evaluation", {})
    train_cfg = cfg["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    charset = state.get("charset", data_cfg.get("charset", ""))
    num_classes = state.get("num_classes", len(charset) + 1)

    model_cfg = cfg["model"]
    model_cfg["num_classes"] = num_classes
    model = CRNN(model_cfg).to(device)
    model.load_state_dict(state["model"])
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Dataset
    encoder = LabelEncoder(charset)
    use_synth = data_cfg.get("use_synthtext", False)
    use_iiit5k = data_cfg.get("use_iiit5k", False)

    dataset = build_combined_dataset(
        encoder,
        synthtext_dir=data_cfg.get("synthtext_dir") if use_synth else None,
        iiit5k_dir=data_cfg.get("iiit5k_dir") if use_iiit5k else None,
        training=False,
    )
    print(f"Dataset: {len(dataset)} samples")

    loader = DataLoader(
        dataset,
        batch_size=eval_cfg.get("batch_size", train_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=eval_cfg.get("num_workers", train_cfg.get("num_workers", 4)),
        collate_fn=ocr_collate_fn,
    )

    # Evaluate
    beam_width = eval_cfg.get("beam_width", 5)
    results = evaluate(model, loader, encoder, device, beam_width=beam_width)

    print(f"\n{'=' * 40}")
    print(f"  Samples: {results['n_samples']}")
    print(f"  Beam width: {beam_width}")
    print(f"\n  Greedy search  —  CER: {results['greedy_cer']:.4f}   WER: {results['greedy_wer']:.4f}")
    print(f"  Beam search    —  CER: {results['beam_cer']:.4f}   WER: {results['beam_wer']:.4f}")
    print(f"{'=' * 40}\n")


if __name__ == "__main__":
    main()
