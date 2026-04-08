#!/usr/bin/env python3
"""Export CRNN PyTorch checkpoint -> ONNX -> TFLite (FP32, FP16, INT8) for Android.

Pipeline
--------
1. Load .pt checkpoint -> ONNX (dynamic width & time axes)
2. Validate ONNX vs PyTorch via onnxruntime (max diff < 1e-4)
3. ONNX -> TFLite FP32, FP16, INT8 using onnx2tf
   - INT8 uses a representative dataset (real images if available, else synthetic)
4. Benchmark: model size, latency, greedy-CTC CER vs PyTorch
5. Write conversion_report.txt

Usage
-----
    python scripts/export.py --checkpoint models/checkpoints/crnn_best.pt \\
                             [--config path/to/config.yaml]
    python scripts/export.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ==============================================================================
# Step 1 - PyTorch -> ONNX
# ==============================================================================

def export_to_onnx(
    model: torch.nn.Module,
    output_path: str | Path,
    input_width: int = 256,
    opset_version: int = 15,
) -> Path:
    """Export the CRNN to ONNX with dynamic batch and width axes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy = torch.randn(1, 1, 32, input_width, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size", 3: "width"},
            "output": {0: "time_steps", 1: "batch_size"},
        },
        dynamo=False,
    )
    return output_path


# ==============================================================================
# Step 2 - ONNX validation (onnxruntime vs PyTorch)
# ==============================================================================

def validate_onnx(
    onnx_path: str | Path,
    model: torch.nn.Module,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Run identical inputs through PyTorch and ONNX; assert |diff| < atol."""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    results: dict[str, Any] = {"widths_tested": [], "max_diff": 0.0, "passed": True}
    model.eval()

    for w in [64, 128, 192, 256, 384, 512]:
        x = torch.randn(1, 1, 32, w)
        with torch.no_grad():
            pt_out = model(x).numpy()

        ort_out = sess.run(None, {input_name: x.numpy()})[0]
        if ort_out.shape != pt_out.shape:
            if ort_out.shape == (pt_out.shape[1], pt_out.shape[0], pt_out.shape[2]):
                ort_out = ort_out.transpose(1, 0, 2)
            else:
                raise AssertionError(
                    f"Shape mismatch: pytorch={pt_out.shape}, onnx={ort_out.shape}"
                )

        diff = float(np.abs(ort_out - pt_out).max())
        results["widths_tested"].append(w)
        results["max_diff"] = max(results["max_diff"], diff)
        if diff > atol:
            results["passed"] = False

    return results


# ==============================================================================
# Step 3 - ONNX -> TFLite via onnx2tf
# ==============================================================================

def convert_onnx_to_tflite(
    onnx_path: str | Path,
    output_dir: str | Path,
    input_width: int = 256,
    representative_dataset: Callable[[], list[np.ndarray]] | None = None,
) -> dict[str, Path]:
    """Convert ONNX to TFLite variants: FP32 (default), FP16, INT8 (if rep dataset)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Path] = {}

    base_cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", str(onnx_path),
        "-o", str(output_dir),
        "-tb", "flatbuffer_direct",
        "-nuo",
        "-b", "1",
        "-ois", f"1,1,32,{input_width}",
    ]

    # FP32
    r = subprocess.run(base_cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"onnx2tf FP32 conversion failed:\n{r.stderr}")
    fp32 = output_dir / "model_float32.tflite"
    if not fp32.exists():
        candidates = list(output_dir.glob("*.tflite"))
        if candidates:
            fp32 = candidates[0]
        else:
            raise FileNotFoundError(f"No TFLite file in {output_dir} after FP32 conversion")
    results["fp32"] = fp32

    # FP16
    r = subprocess.run(base_cmd + ["-ett", "float16"], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"Warning: FP16 conversion failed:\n{r.stderr}")
    else:
        fp16 = output_dir / "model_float16.tflite"
        if not fp16.exists():
            candidates = list(output_dir.glob("*float16*.tflite"))
            if candidates:
                fp16 = candidates[0]
            else:
                print("Warning: FP16 TFLite not found after conversion")
        else:
            results["fp16"] = fp16

    # INT8
    if representative_dataset is not None:
        rep_dir = output_dir / "rep_data"
        if rep_dir.exists():
            shutil.rmtree(rep_dir)
        rep_dir.mkdir(parents=True)
        for i, sample in enumerate(representative_dataset()):
            np.save(rep_dir / f"sample_{i}.npy", sample)

        samples = sorted(rep_dir.glob("sample_*.npy"))
        if not samples:
            print("Warning: No representative samples saved for INT8")
        else:
            cmd = base_cmd + [
                "-ett", "full_integer_quant",
                "-oiqt",
            ]
            for s in samples:
                cmd += ["-cind", "input", str(s)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                print(f"Warning: INT8 conversion returned {r.returncode}")
                if r.stderr:
                    print(f"stderr: {r.stderr}")

            # Look for quantized TFLite files produced by onnx2tf
            # Prefer full_integer_quant, fallback to integer_quant or any int8/quant file
            candidates = (
                sorted(output_dir.glob("*full_integer_quant*.tflite")) +
                sorted(output_dir.glob("*integer_quant*.tflite")) +
                sorted(output_dir.glob("*int8*.tflite")) +
                sorted(output_dir.glob("*quant*.tflite"))
            )
            if candidates:
                int8 = candidates[0]
                results["int8"] = int8
                print(f"  -> INT8: {int8} ({int8.stat().st_size/1024/1024:.2f} MB)")
            else:
                print("Warning: No INT8 TFLite file found after conversion")

    return results


# ==============================================================================
# Step 4 - Inference & Benchmark
# ==============================================================================

def run_tflite_inference(
    tflite_path: str | Path,
    inputs: list[np.ndarray],
) -> list[np.ndarray]:
    """Run inputs through TFLite model; handles uint8 / float16 / float32.

    Each input is expected as (B, 1, 32, W) NCHW.  The TFLite model
    uses NHWC layout (B, 32, W, 1) with a flexible width dimension.
    We resize the input tensor per-batch so that variable-width images work.
    """
    import ai_edge_litert.interpreter as tflite_interpreter

    interpreter = tflite_interpreter.Interpreter(model_path=str(tflite_path))

    inp_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    expected_dtype = inp_det["dtype"]

    outputs: list[np.ndarray] = []
    for inp in inputs:
        # Convert NCHW (B,1,32,W) -> NHWC (B,32,W,1)
        if inp.ndim == 4 and inp.shape[1] == 1 and inp.shape[2] == 32:
            inp = np.transpose(inp, (0, 2, 3, 1))

        # Resize to actual input dimensions (dynamic width)
        target_shape = [inp.shape[0], inp.shape[1], inp.shape[2], 1]
        interpreter.resize_tensor_input(inp_det["index"], target_shape)
        interpreter.allocate_tensors()

        if expected_dtype in (np.uint8, np.int8):
            scale, zp = inp_det.get("quantization", (1.0, 0))
            inp = np.round(inp / scale + zp).astype(expected_dtype)
        elif expected_dtype == np.float16:
            inp = inp.astype(np.float16)

        interpreter.set_tensor(inp_det["index"], inp)
        interpreter.invoke()
        out = interpreter.get_tensor(out_det["index"])
        if out.dtype == np.float16:
            out = out.astype(np.float32)
        outputs.append(out)
    return outputs


def ctc_greedy_decode_from_logits(
    logits: np.ndarray, blank_idx: int = 0, encoder: Any = None
) -> list[str]:
    """Greedy CTC decode from logits (T, B, C) or (B, T, C)."""
    if logits.ndim != 3:
        raise ValueError(f"logits must be 3D, got {logits.ndim}D")
    if logits.shape[0] < logits.shape[1]:
        logits = np.transpose(logits, (1, 0, 2))  # -> (T, B, C)
    preds = np.argmax(logits, axis=2)  # (T, B)
    B = preds.shape[1]
    strings: list[str] = []
    for b in range(B):
        seq: list[int] = []
        prev = -1
        for t in range(preds.shape[0]):
            idx = int(preds[t, b])
            if idx != blank_idx and idx != prev:
                seq.append(idx)
            prev = idx
        if encoder is not None:
            strings.append(encoder.decode_ctc(seq))
        else:
            strings.append(str(seq))
    return strings


def levenshtein(a: str, b: str) -> int:
    """Minimum edit distance between two strings."""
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


def benchmark_models(
    model: torch.nn.Module,
    encoder: Any,
    tflite_variants: dict[str, Path],
    num_images: int = 200,
    input_width: int = 256,
) -> dict[str, Any]:
    """Benchmark TFLite models vs PyTorch: size, latency, CER via greedy CTC."""
    rng = np.random.RandomState(99)
    inputs = [rng.uniform(0.1, 0.9, size=(1, 1, 32, input_width)).astype(np.float32) for _ in range(num_images)]

    # Warmup - identify variants that can run
    valid_variants: dict[str, Path] = {}
    for name, path in tflite_variants.items():
        try:
            run_tflite_inference(path, inputs[:3])
            valid_variants[name] = path
        except Exception as e:
            print(f"Warning: Warmup failed for {name}: {type(e).__name__}: {e}")
    # PyTorch warmup (best-effort)
    try:
        run_pytorch_inference(model, inputs[:3])
    except Exception as e:
        print(f"Warning: PyTorch warmup failed: {e}")

    def timed(fn, data, warmup=5) -> float:
        for inp in data[:warmup]:
            fn([inp])
        t0 = time.perf_counter()
        for inp in data[warmup:]:
            fn([inp])
        return (time.perf_counter() - t0) / (len(data) - warmup) * 1000

    # PyTorch reference strings (greedy decode)
    pt_logits = run_pytorch_inference(model, inputs)
    pt_strs: list[str] = []
    for logits in pt_logits:
        pt_strs.extend(ctc_greedy_decode_from_logits(logits, encoder.blank_idx, encoder))

    results: dict[str, Any] = {
        "pytorch": {"latency_ms": round(timed(lambda d: run_pytorch_inference(model, d), inputs), 2)}
    }

    # Benchmark only variants that warmed up successfully
    for name, path in valid_variants.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        try:
            latency = round(timed(lambda d, p=path: run_tflite_inference(p, d), inputs), 2)
            tflite_logits = run_tflite_inference(path, inputs)
            tflite_strs: list[str] = []
            for logits in tflite_logits:
                tflite_strs.extend(ctc_greedy_decode_from_logits(logits, encoder.blank_idx, encoder))

            total_ed = 0
            total_chars = 0
            for ps, ts in zip(pt_strs, tflite_strs):
                total_ed += levenshtein(ps, ts)
                total_chars += len(ps)
            cer = total_ed / max(total_chars, 1)

            results[name] = {
                "size_mb": round(size_mb, 2),
                "latency_ms": latency,
                "cer_vs_pytorch": round(cer, 6),
            }
        except Exception as e:
            print(f"Warning: Benchmark failed for {name}: {type(e).__name__}: {e}")
            results[name] = {
                "size_mb": round(size_mb, 2),
                "latency_ms": None,
                "cer_vs_pytorch": None,
            }

    results["num_images"] = num_images
    return results


def run_pytorch_inference(
    model: torch.nn.Module,
    inputs: list[np.ndarray],
) -> list[np.ndarray]:
    model.eval()
    with torch.no_grad():
        return [model(torch.from_numpy(x).float()).numpy() for x in inputs]


# ==============================================================================
# Representative dataset (real if available, else synthetic)
# ==============================================================================

def load_representative_dataset_from_images(
    encoder: Any,
    max_images: int = 100,
    input_width: int = 256,
) -> Callable[[], list[np.ndarray]]:
    """Build a representative dataset generator using real images if available.

    Returns a callable that yields a list of samples, each with shape (1, 1, 32, input_width)
    in NCHW layout to match the ONNX model's expected input format.
    Falls back to synthetic noise patterns if dataset paths are inaccessible.
    """
    from ocr.datasets import build_combined_dataset
    from ocr.config import load_config

    cfg = load_config()
    data_cfg = cfg["dataset"]
    synth_dir = data_cfg.get("synthtext_dir")
    iiit5k_dir = data_cfg.get("iiit5k_dir")

    # Try to build dataset if either source is configured
    if synth_dir or iiit5k_dir:
        try:
            dataset = build_combined_dataset(
                encoder,
                synthtext_dir=synth_dir,
                iiit5k_dir=iiit5k_dir,
                training=False,
                target_height=32,
                min_width=64,
                max_width=input_width,
            )
            if len(dataset) > 0:
                n = min(len(dataset), max_images)
                indices = np.random.choice(len(dataset), size=n, replace=False)
                samples = []
                for idx in indices:
                    item = dataset[idx]
                    # Dataset image: (1, H, W) -> convert to (1, 1, 32, W) NCHW
                    img = item["image"].numpy().astype(np.float32)  # (1, H, W)
                    # Convert to HWC for cv2: (H, W, 1)
                    img = np.transpose(img, (1, 2, 0))
                    img = cv2.resize(img, (input_width, 32), interpolation=cv2.INTER_LINEAR)  # (32, W, 1)
                    # Convert to CHW: (1, 32, W)
                    img = np.transpose(img, (2, 0, 1))
                    # Add batch dim: (1, 1, 32, W)
                    img = np.expand_dims(img, axis=0)
                    samples.append(img.astype(np.float32))
                return lambda: samples
        except Exception as e:
            print(f"Warning: could not load real dataset for rep data: {e}")

    # Fallback: synthetic noise patterns
    rng = np.random.RandomState(123)
    def make_synthetic():
        samples = []
        for _ in range(max_images):
            img = rng.uniform(0.2, 0.8, size=(1, 1, 32, input_width)).astype(np.float32)
            samples.append(img)
        return samples
    return make_synthetic


# ==============================================================================
# Report
# ==============================================================================

def write_report(report: dict[str, Any], output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=" * 60, "  TFLite Export Report", "=" * 60, "",
        f"  Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Benchmark images: {report.get('num_images', 'N/A')}", "",
        "-" * 40, "  Model Sizes", "-" * 40,
    ]
    for k in ("int8", "fp16", "fp32"):
        if k in report:
            lines.append(f"  {k:>15s}: {report[k]['size_mb']:>8.2f} MB")
    lines += ["", "-" * 40, "  Latency (avg ms / image)", "-" * 40]
    for k in ("pytorch", "int8", "fp16", "fp32"):
        if k in report:
            lines.append(f"  {k:>15s}: {report[k]['latency_ms']:>8.2f} ms")
    lines += ["", "-" * 40, "  CER vs PyTorch (greedy CTC)", "-" * 40]
    for k in ("int8", "fp16", "fp32"):
        if k in report:
            lines.append(f"  {k:>15s}: {report[k]['cer_vs_pytorch']:>8.6f}")
    lines += [
        "", "-" * 40, "  ONNX Validation", "-" * 40,
        f"  Passed: {report.get('onnx_valid', False)}",
        f"  Max diff: {report.get('onnx_max_diff', 'N/A')}",
        f"  Widths tested: {report.get('onnx_widths_tested', [])}",
        "", "-" * 40, "  Conversion Notes", "-" * 40,
        "  * ONNX: dynamic width, dynamic time steps.",
        "  * TFLite: fixed input shape (1, 1, 32, 256). Android app resizes.",
        "  * Conversion: PyTorch -> ONNX -> TFLite via onnx2tf flatbuffer_direct.",
        "  * INT8: full integer quantization with representative dataset.",
        "  * FP16: weight-only float16 quantization (recommended for GPU delegate).",
        "", "=" * 60,
    ]
    out.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Export CRNN to TFLite")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Create synthetic checkpoint, run full pipeline")
    args = parser.parse_args()

    from ocr.config import load_config
    from ocr.crnn import CRNN
    from ocr.datasets import LabelEncoder

    cfg = load_config(args.config) if args.config else load_config()
    model_cfg = cfg["model"]
    export_cfg = cfg.get("export", {})
    root = Path(cfg.get("project_root", "."))

    # --- Resolve checkpoint ---
    if args.dry_run:
        print("Dry-run: generating synthetic checkpoint...")
        charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
        model_cfg["num_classes"] = len(charset) + 1
        model_cfg["pretrained"] = False
        py_model = CRNN(model_cfg)
        ckpt_path = root / "models/checkpoints/crnn_dryrun.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": py_model.state_dict(),
            "num_classes": model_cfg["num_classes"],
            "charset": charset,
        }, ckpt_path)
    elif args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = root / "models/checkpoints/crnn_best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    charset = state.get("charset", "")
    num_classes = state.get("num_classes", len(charset) + 1 if charset else model_cfg.get("num_classes", 96))
    model_cfg["num_classes"] = num_classes

    py_model = CRNN(model_cfg)
    py_model.load_state_dict(state["model"])
    py_model.eval()

    print(f"Checkpoint: {ckpt_path}  |  num_classes={num_classes}")
    input_width = export_cfg.get("fixed_input_width", 256)
    report: dict[str, Any] = {}

    # --- 1: ONNX ---
    print("\n[1/5] Exporting to ONNX (dynamic width axes)...")
    onnx_path = export_to_onnx(
        py_model,
        output_path=root / export_cfg.get("onnx", {}).get("output_path", "android/model.onnx"),
        input_width=input_width,
        opset_version=export_cfg.get("onnx", {}).get("opset_version", 15),
    )
    print(f"  -> {onnx_path}")

    # --- 2: Validate ONNX ---
    print("\n[2/5] Validating ONNX export (onnxruntime vs PyTorch)...")
    val = validate_onnx(onnx_path, py_model)
    report["onnx_valid"] = val["passed"]
    report["onnx_max_diff"] = val["max_diff"]
    report["onnx_widths_tested"] = val["widths_tested"]
    print(f"  Passed={val['passed']}  |  max_diff={val['max_diff']:.6e}")
    print(f"  Widths tested: {val['widths_tested']}")

    # --- 3: TFLite conversion ---
    print("\n[3/5] Converting ONNX -> TFLite (FP32, FP16, INT8)...")
    encoder = LabelEncoder(charset)

    # Representative dataset for INT8
    rep_dataset: Callable[[], list[np.ndarray]] | None = None
    if export_cfg.get("tflite", {}).get("quantization", {}).get("enabled", True):
        def rep_gen():
            return load_representative_dataset_from_images(
                encoder,
                max_images=export_cfg.get("tflite", {}).get("quantization", {}).get("representative_samples", 100),
                input_width=input_width,
            )()
        rep_dataset = rep_gen

    tflite_dir = root / "android"
    tflite_paths = convert_onnx_to_tflite(
        onnx_path,
        tflite_dir,
        input_width=input_width,
        representative_dataset=rep_dataset,
    )
    for name, path in tflite_paths.items():
        print(f"  -> {name.upper()}: {path} ({path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Rename TFLite files to expected output names
    rename_map = {
        "fp32": "ocr_fp32.tflite",
        "fp16": "ocr_fp16.tflite",
        "int8": "ocr_int8.tflite",
    }
    renamed_paths = {}
    for name, path in tflite_paths.items():
        if name in rename_map:
            dest = path.with_name(rename_map[name])
            shutil.copyfile(path, dest)
            renamed_paths[name] = dest
        else:
            renamed_paths[name] = path
    tflite_paths = renamed_paths

    # --- 4: Benchmark ---
    num_bench = export_cfg.get("tflite", {}).get("benchmark", {}).get("num_images", 200)
    print(f"\n[4/5] Benchmarking ({num_bench} images)...")
    variants = {k: v for k, v in tflite_paths.items() if k in ("int8", "fp16", "fp32")}
    bench = benchmark_models(py_model, encoder, variants, num_images=num_bench, input_width=input_width)
    report.update(bench)

    # --- 5: Report ---
    print("\n[5/5] Writing conversion report...")
    write_report(report, root / "android/conversion_report.txt")


if __name__ == "__main__":
    main()
