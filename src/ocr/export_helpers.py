"""TF2/Keras model builder that mirrors the PyTorch CRNN architecture.

This module provides a Keras Functional API model equivalent to the
PyTorch CRNN (src/ocr/crnn.py), plus weight-copy utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def build_crnn_keras(
    hidden_size: int = 256,
    num_layers: int = 2,
    dropout: float = 0.3,
    num_classes: int = 96,
    input_width: int = 256,
    pytorch_state: dict | None = None,
) -> Any:
    """Build Keras CRNN model and (optionally) copy weights from PyTorch.

    Architecture (input B,1,H=32,W → output B,C,features=576 → seq → classifier):
        1. MobileNetV3-Small backbone → (B, H'=1, W', C=576)
        2. Conv2D 1x1 576→hidden → BN → ReLU  → (B, H'=1, W', hidden)
        3. Reshape → (B, T=W', hidden), transpose → (T, B, hidden)
        4. BiLSTM × num_layers (merge_mode="concat") → (T, B, hidden*2)
        5. Linear → (T, B, num_classes)

    Parameters
    ----------
    pytorch_state : dict
        state_dict from PyTorch CRNN model (loaded from .pt checkpoint).
        If provided, weights for the SequenceMapping, BiLSTM, and Classifier
        layers will be copied.  MobileNetV3-Small uses ImageNet-pretrained
        weights directly (no copy needed).
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model

    # 1. MobileNetV3-Small backbone (pretrained image weights)
    mn = tf.keras.applications.MobileNetV3Small(
        input_shape=(32, input_width, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze backbone
    mn.trainable = True  # allow fine-tuning
    mn_input = layers.Input(shape=(32, input_width, 3), name="mn_input")
    mn_out = mn(mn_input)  # (B, 1, W', 576)

    # 2. SequenceMapping: Conv2D 576→hidden 1x1 + BN + ReLU
    x = layers.Conv2D(hidden_size, 1, use_bias=False, name="seq_map_conv")(mn_out)
    x = layers.BatchNormalization(name="seq_map_bn", momentum=0.1, epsilon=1e-5)(x)
    x = layers.Activation("relu", name="seq_map_relu")(x)
    # (B, 1, W', hidden) → squeeze height dim → (B, W', hidden)
    x = layers.Reshape((-1, hidden_size), name="seq_reshape")(x)  # (B, T=W', hidden)

    # 3. BiLSTM layers
    for i in range(num_layers):
        seq = i < num_layers - 1
        lstm_d = dropout if (num_layers > 1 or i == 0) else 0.0
        fwd = layers.LSTM(
            hidden_size, return_sequences=seq, dropout=lstm_d,
            name=f"lstm_fwd_{i}",
        )(x)
        bwd = layers.LSTM(
            hidden_size, return_sequences=seq, dropout=lstm_d,
            go_backwards=True,
            name=f"lstm_bwd_{i}",
        )(x)
        x = layers.Concatenate(name=f"lstm_concat_{i}")([fwd, bwd])

    # 4. Classifier
    logits = layers.Dense(num_classes, name="classifier")(x)  # (B, T, C)

    # 5. Transpose to (T, B, C) for CTC compatibility
    # CTC loss expects (seq_len, batch, classes)
    logits = layers.Lambda(
        lambda t: tf.transpose(t, [1, 0, 2]),
        name="transpose_tbk",
    )(logits)

    # Full model: input is (B, 32, W, 3) — we accept grayscale via channel repeat
    model = Model(mn_input, logits, name="crnn_keras")

    # --- Copy weights from PyTorch state dict ---
    if pytorch_state is not None:
        _copy_pt_to_keras_weights(model, pytorch_state, hidden_size)

    return model


def _copy_pt_to_keras_weights(keras_model: Any, pt_state: dict, hidden_size: int) -> None:
    """Copy SequenceMapping, BiLSTM, and Classifier weights from PyTorch to Keras."""
    import tensorflow as tf

    # ---------------------------------------------------------------
    # SequenceMapping: Conv2D 1x1 + BN + ReLU
    # PyTorch: (hidden, 576, 1, 1) + BN (weight, bias, running_mean, running_var)
    # Keras:   conv2d "seq_map_conv" + bn "seq_map_bn"
    # ---------------------------------------------------------------
    # Conv weights: PT (out, in, 1, 1) → Keras (1, 1, in, out)
    pt_conv_w = pt_state["map.block.0.weight"]  # (hidden, 576, 1, 1)
    tf_conv_w = np.transpose(pt_conv_w.numpy(), (2, 3, 1, 0))  # (1, 1, 576, hidden)
    seq_map_conv = keras_model.get_layer("seq_map_conv")
    seq_map_conv.set_weights([tf_conv_w])  # no bias for Conv2D(use_bias=False)

    # BN: PT (weight, bias, running_mean, running_var) → Keras (gamma, beta, mean, var)
    bn_w = pt_state["map.block.1.weight"].numpy()
    bn_b = pt_state["map.block.1.bias"].numpy()
    bn_rm = pt_state["map.block.1.running_mean"].numpy()
    bn_rv = pt_state["map.block.1.running_var"].numpy()
    seq_map_bn = keras_model.get_layer("seq_map_bn")
    seq_map_bn.set_weights([bn_w, bn_b, bn_rm, bn_rv])

    # ---------------------------------------------------------------
    # BiLSTM
    # PyTorch LSTM has 4 gate weights per layer, stacked as one matrix:
    #   weight_ih_l0: (4*hidden, input_size)
    #   weight_hh_l0: (4*hidden, hidden_size)   (but bidirectional doubles hidden_size)
    # Actually for the first layer, input_size=hidden_size (from SequenceMapping output).
    # For bidirectional, forward uses hidden and backward uses hidden, each with
    # weight_ih (hidden, hidden) and weight_hh (hidden, hidden).
    #
    # Keras LSTM expects per gate:
    #   kernel: (input_size, 4*hidden)  [i, c, f, o order]
    #   recurrent_kernel: (hidden, 4*hidden)
    #   bias: (4*hidden,)  or (2*4*hidden,) for fused
    #
    # PyTorch gate order: i, f, c, o
    # Keras gate order: i, c, f, o  → need to reorder
    # ---------------------------------------------------------------
    for layer_idx in range(keras_model.count_params() > 1_000_000 and 2 or 0):
        pass  # We'll do this properly below

    # Copy BiLSTM weights
    for i in range(2):  # 2 layers
        is_first = i == 0
        input_dim = hidden_size
        if not is_first:
            input_dim = hidden_size * 2  # concat of bidirectional

        for direction in ["", "_reverse"]:
            dir_label = "fwd" if not direction else "bwd"
            suffix = direction

            # PT gate matrices
            pt_w_ih = pt_state[f"rnn.weight_ih_l{i}{suffix}"]  # (4*hidden, input_dim)
            pt_w_hh = pt_state[f"rnn.weight_hh_l{i}{suffix}"]  # (4*hidden, hidden_size)
            pt_b_ih = pt_state[f"rnn.bias_ih_l{i}{suffix}"]    # (4*hidden,)
            pt_b_hh = pt_state[f"rnn.bias_hh_l{i}{suffix}"]    # (4*hidden,)

            # PyTorch gate order: i, f, c, o → Keras: i, c, f, o
            def reorder_gates(w):
                """Gate reorder from PT order (i,f,c,o) to Keras (i,c,f,o)."""
                if w.shape[0] != 4 * hidden_size:
                    return w
                h = hidden_size
                i_g = w[:h]
                f_g = w[h:2 * h]
                c_g = w[2 * h:3 * h]
                o_g = w[3 * h:]
                return np.concatenate([i_g, c_g, f_g, o_g], axis=0)

            w_ih = reorder_gates(np.transpose(pt_w_ih.numpy(), (1, 0)))  # (input_dim, 4*hidden)
            w_hh = reorder_gates(np.transpose(pt_w_hh.numpy(), (1, 0)))  # (hidden, 4*hidden)
            # Keras bias might be summed: Keras LSTM has kernel_bias + recurrent_bias = single bias
            bias = reorder_gates(pt_b_ih.numpy()) + reorder_gates(pt_b_hh.numpy())

            # Find the Keras LSTM layer for this direction
            layer_name = f"lstm_{dir_label}_{i}"
            lstm_layer = keras_model.get_layer(layer_name)
            lstm_layer.set_weights([w_ih.astype(np.float32), w_hh.astype(np.float32), bias.astype(np.float32)])

    # ---------------------------------------------------------------
    # Classifier: Linear(hidden*2, num_classes)
    # PT: (num_classes, hidden*2) + (num_classes,)
    # Keras Dense: (hidden*2, num_classes) + (num_classes,)
    # ---------------------------------------------------------------
    clf_w = pt_state["classifier.weight"].numpy()  # (C, 2*hidden)
    clf_b = pt_state["classifier.bias"].numpy()    # (C,)
    classifier = keras_model.get_layer("classifier")
    classifier.set_weights([clf_w.T, clf_b])


def representative_dataset_gen(
    num_samples: int = 100,
    input_width: int = 256,
):
    """Generate representative grayscale image tensors for TFLite quantization."""
    rng = np.random.RandomState(42)
    for _ in range(num_samples):
        # (1, 32, W, 3) — repeat grayscale to 3 channels for MobileNetV3
        img_gray = np.ones((32, input_width), dtype=np.float32)
        for _ in range(rng.randint(2, 8)):
            x = rng.randint(0, input_width - 20)
            w = rng.randint(5, 30)
            img_gray[:, x:x + w] *= rng.uniform(0.1, 0.7)
        np.clip(img_gray, 0, 1, out=img_gray)
        # Prepend 1 for grayscale channel, then expand to 3 channels
        img_rgb = np.stack([img_gray, img_gray, img_gray], axis=-1)  # (H, W, 3)
        img_rgb = img_rgb[np.newaxis, ...]  # (1, H, W, 3)
        yield [img_rgb.astype(np.float32)]
