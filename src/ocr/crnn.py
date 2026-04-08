"""CRNN: MobileNetV3-Small + BiLSTM + CTC for scene text recognition."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


# ---------------------------------------------------------------------------
# CNN feature extractor
# ---------------------------------------------------------------------------

class MobileNetV3FeatureExtractor(nn.Module):
    """MobileNetV3-Small without the classifier head.

    Accepts 3x32xW images and produces feature maps of shape (576, 1, W').
    The spatial height is reduced to 1 by the final avg-pool-like downsampling.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        # All layers before the classifier / avgpool
        self.features = model.features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)  # (B, 576, 1, W')


# ---------------------------------------------------------------------------
# Sequence mapping
# ---------------------------------------------------------------------------

class SequenceMapping(nn.Module):
    """Linear projection between CNN output channels and LSTM hidden size."""

    def __init__(self, cnn_channels: int, hidden_size: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cnn_channels, hidden_size, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# CRNN
# ---------------------------------------------------------------------------

class CRNN(nn.Module):
    """CRNN for text recognition.

    Architecture
    ------------
    CNN backbone  : MobileNetV3-Small (ImageNet-pretrained, fine-tuned)
    Sequence model: 2-layer BiLSTM (hidden_size, dropout)
    Classifier    : Linear(hidden_size, num_classes)

    Input
    -----
    x : (B, 1, H=32, W) grayscale images — replicated to 3 channels internally.

    Output
    ------
    logits : (T, B, num_classes) raw per-timestep character predictions.

    After the CNN, features are (B, C, 1, W') → squeezed along height to
    (W', B, C) which becomes the (T, B, C) sequence for the LSTM.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        lstm_cfg = cfg.get("lstm", {})
        hidden_size = lstm_cfg.get("hidden_size", 256)
        num_layers = lstm_cfg.get("num_layers", 2)
        dropout = lstm_cfg.get("dropout", 0.3)
        num_classes = cfg.get("num_classes", 96)
        pretrained = cfg.get("pretrained", True)

        self.cnn = MobileNetV3FeatureExtractor(pretrained=pretrained)
        cnn_out_channels = 576  # MobileNetV3-Small final feature dim

        self.map = SequenceMapping(cnn_out_channels, hidden_size)

        self.rnn = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, H, W) → (B, 3, H, W)
        if x.shape[1] == 1:
            x = torch.cat([x, x, x], dim=1)

        features = self.cnn(x)                    # (B, 576, 1, W')
        features = self.map(features)              # (B, hidden, 1, W')
        features = features.squeeze(2)             # (B, hidden, W')
        features = features.permute(2, 0, 1)       # (T=W', B, hidden)

        rnn_out, _ = self.rnn(features)            # (T, B, hidden*2)
        logits = self.classifier(rnn_out)          # (T, B, num_classes)
        return logits

    def ctc_decode_greedy(self, logits: torch.Tensor) -> list[list[int]]:
        """Greedy CTC decoding: argmax per timestep, collapse repeats."""
        preds = logits.argmax(dim=2)  # (T, B)
        results: list[list[int]] = []
        for b in range(preds.size(1)):
            seq = []
            prev = -1
            for t in range(preds.size(0)):
                idx = preds[t, b].item()
                if idx != 0 and idx != prev:  # 0 = blank
                    seq.append(idx)
                prev = idx
            results.append(seq)
        return results

    def ctc_decode_beam(self, logits: torch.Tensor, beam_width: int = 5) -> list[list[int]]:
        """Beam search CTC decoding.

        Each prefix is stored as a tuple (probability, label_sequence).
        Blank token (0) extends the beam without appending a character.
        """
        log_probs = logits.log_softmax(dim=2)  # (T, B, C)
        T, B, C = log_probs.shape
        results: list[list[int]] = []

        for b in range(B):
            # Beam elements: (log_prob, label_tuple)
            beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]

            for t in range(T):
                new_beam: dict[tuple[int, ...], float] = {}
                for lp, prefix in beam:
                    for c in range(C):
                        prob = lp + log_probs[t, b, c].item()
                        if c == 0:
                            # Blank — keep prefix as-is
                            key = prefix
                            new_beam[key] = max(new_beam.get(key, float("-inf")), prob)
                        else:
                            new_prefix = prefix
                            if not prefix or prefix[-1] != c:
                                new_prefix = prefix + (c,)
                            else:
                                # Same char repeated — collapse (CTC rule)
                                pass
                            new_beam[new_prefix] = max(new_beam.get(new_prefix, float("-inf")), prob)

                # Keep top beam_width entries
                ranked = sorted(new_beam.items(), key=lambda x: x[1], reverse=True)
                beam = [(lp, pfx) for pfx, lp in ranked[:beam_width]]

            # Best hypothesis
            beam.sort(key=lambda x: x[0], reverse=True)
            results.append(list(beam[0][1]) if beam else [])

        return results


def build_crnn(cfg: dict[str, Any]) -> CRNN:
    """Build CRNN from the 'model' section of config."""
    return CRNN(cfg)
