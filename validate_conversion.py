#!/usr/bin/env python3
"""Validate the CoreML conversion by comparing PyTorch and CoreML outputs.

Usage:
    python validate_conversion.py --mlpackage sharp.mlpackage [--image test.jpg]

Runs inference on both PyTorch and CoreML, reports max/mean absolute difference
for each output tensor.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

SHARP_SRC = Path(__file__).resolve().parent.parent / "ml-sharp-main" / "src"
sys.path.insert(0, str(SHARP_SRC))

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Validate CoreML SHARP model")
    parser.add_argument("--mlpackage", type=Path, required=True, help="Path to .mlpackage")
    parser.add_argument("--image", type=Path, default=None, help="Test image (optional, uses random if omitted)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="PyTorch checkpoint")
    args = parser.parse_args()

    import coremltools as ct

    # Apply patches
    from convert_to_coreml import apply_all_patches, load_sharp_model, SHARPCoreMLWrapper
    apply_all_patches()

    # Load PyTorch model
    predictor = load_sharp_model(args.checkpoint, device="cpu")
    wrapper = SHARPCoreMLWrapper(predictor)
    wrapper.eval()

    # Prepare input
    if args.image:
        from sharp.utils import io as sharp_io
        image_np, _, f_px = sharp_io.load_rgb(args.image)
        height, width = image_np.shape[:2]
        image_pt = torch.from_numpy(image_np.copy()).float().permute(2, 0, 1) / 255.0
        image_pt = torch.nn.functional.interpolate(
            image_pt[None], size=(1536, 1536), mode="bilinear", align_corners=True
        )
        disparity = torch.tensor([f_px / width]).float()
        LOGGER.info("Using image %s (f_px=%.1f)", args.image, f_px)
    else:
        image_pt = torch.randn(1, 3, 1536, 1536).clamp(0, 1)
        disparity = torch.tensor([0.5])
        LOGGER.info("Using random test image")

    # PyTorch inference
    LOGGER.info("Running PyTorch inference...")
    with torch.no_grad():
        pt_outputs = wrapper(image_pt, disparity)

    # CoreML inference
    LOGGER.info("Running CoreML inference...")
    mlmodel = ct.models.MLModel(str(args.mlpackage))
    coreml_inputs = {
        "image": image_pt.numpy(),
        "disparity_factor": disparity.numpy(),
    }
    cm_outputs = mlmodel.predict(coreml_inputs)

    # Compare
    names = ["mean_vectors", "singular_values", "quaternions", "colors", "opacities"]
    all_pass = True
    for name, pt_tensor in zip(names, pt_outputs):
        pt_np = pt_tensor.numpy()
        cm_np = cm_outputs[name]
        max_diff = np.max(np.abs(pt_np - cm_np))
        mean_diff = np.mean(np.abs(pt_np - cm_np))
        rel_err = mean_diff / (np.mean(np.abs(pt_np)) + 1e-8)
        status = "PASS" if max_diff < 0.1 else "FAIL"
        if status == "FAIL":
            all_pass = False
        LOGGER.info(
            "  %s: %s  max=%.6f  mean=%.6f  rel=%.4f%%",
            name, status, max_diff, mean_diff, rel_err * 100
        )

    if all_pass:
        LOGGER.info("All outputs match within tolerance.")
    else:
        LOGGER.warning("Some outputs exceed tolerance! Check fp16 precision loss.")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
