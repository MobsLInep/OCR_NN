#!/usr/bin/env python3
"""Test script to verify predict.py functionality with synthetic data."""

import subprocess
import sys
import numpy as np
import cv2
from pathlib import Path
import torch
import yaml

# Add src to path
sys.path.insert(0, 'src')

from ocr.crnn import CRNN
from ocr.datasets import LabelEncoder

def create_dummy_checkpoint():
    """Create a synthetic checkpoint for testing."""
    # Create a simple charset
    charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "

    # Model config matching our architecture
    model_cfg = {
        'num_classes': len(charset) + 1,  # +1 for blank
        'pretrained': False,  # Don't load pretrained weights for faster testing
        'lstm': {'hidden_size': 256, 'num_layers': 2, 'dropout': 0.3}
    }

    # Create model
    model = CRNN(model_cfg)

    # Create dummy checkpoint
    checkpoint = {
        'model': model.state_dict(),
        'charset': charset,
        'num_classes': len(charset) + 1
    }

    # Save checkpoint
    ckpt_path = Path('test_checkpoint.pt')
    torch.save(checkpoint, ckpt_path)
    return ckpt_path, charset

def create_test_image(text="hello"):
    """Create a synthetic word image for testing."""
    # Create a blank image
    img = np.ones((32, 200, 1), dtype=np.uint8) * 255  # White background

    # Add some simple text-like patterns (just for shape, not readable)
    # Draw a few rectangles to simulate text
    cv2.rectangle(img, (10, 10), (30, 22), 0, -1)  # First char
    cv2.rectangle(img, (40, 8), (60, 25), 0, -1)   # Second char
    cv2.rectangle(img, (70, 12), (90, 20), 0, -1)  # Third char
    cv2.rectangle(img, (100, 10), (120, 22), 0, -1) # Fourth char
    cv2.rectangle(img, (130, 8), (150, 25), 0, -1)  # Fifth char

    return img

def main():
    print("Testing predict.py functionality...")

    # Create dummy checkpoint
    ckpt_path, charset = create_dummy_checkpoint()
    print(f"Created dummy checkpoint: {ckpt_path}")

    # Create test image
    test_img = create_test_image("test")
    img_path = Path("test_image.png")
    cv2.imwrite(str(img_path), test_img)
    print(f"Created test image: {img_path}")

    try:
        # Test predict.py with greedy decoding (default)
        print("\n--- Testing greedy decoding ---")
        result = subprocess.run([
            sys.executable, 'scripts/predict.py',
            '--checkpoint', str(ckpt_path),
            '--image', str(img_path)
        ], capture_output=True, text=True, cwd='.')

        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        print("Return code:", result.returncode)

        if result.returncode != 0:
            print("ERROR: predict.py failed!")
            return False

        # Test predict.py with beam search
        print("\n--- Testing beam search decoding ---")
        result = subprocess.run([
            sys.executable, 'scripts/predict.py',
            '--checkpoint', str(ckpt_path),
            '--image', str(img_path),
            '--beam'
        ], capture_output=True, text=True, cwd='.')

        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        print("Return code:", result.returncode)

        if result.returncode != 0:
            print("ERROR: predict.py with beam search failed!")
            return False

        print("\n✓ All predict.py tests passed!")
        return True

    finally:
        # Cleanup
        if ckpt_path.exists():
            ckpt_path.unlink()
        if img_path.exists():
            img_path.unlink()
        print("Cleaned up test files")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)