#!/usr/bin/env python3
"""Generate a PLY from a test image via SHARP Python pipeline.

This is a golden-path validation: if MetalSplatter renders this PLY correctly,
then the CoreML model + our Swift unprojection are the issue, not MetalSplatter.

Usage:
    cd scripts
    source venv/bin/activate
    python validate_ply.py -i /path/to/test_image.jpg -o /tmp/test_output.ply
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SHARP_SRC = Path(__file__).resolve().parent.parent / "ml-sharp-main" / "src"
sys.path.insert(0, str(SHARP_SRC))

from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import save_ply, unproject_gaussians

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    device = "mps" if torch.mps.is_available() else "cpu"
    LOGGER.info("Using device: %s", device)

    LOGGER.info("Loading model...")
    state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    predictor.to(device)

    LOGGER.info("Loading image: %s", args.input)
    image, _, f_px = io.load_rgb(args.input)
    height, width = image.shape[:2]
    LOGGER.info("Image size: %dx%d, f_px=%.2f", width, height, f_px)

    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    internal_shape = (1536, 1536)
    image_resized = F.interpolate(
        image_pt[None], size=internal_shape, mode="bilinear", align_corners=True
    )

    LOGGER.info("Running inference...")
    with torch.no_grad():
        gaussians_ndc = predictor(image_resized, disparity_factor)

    # Log raw output stats
    mv = gaussians_ndc.mean_vectors
    sv = gaussians_ndc.singular_values
    qt = gaussians_ndc.quaternions
    cl = gaussians_ndc.colors
    op = gaussians_ndc.opacities
    LOGGER.info("Raw NDC output stats:")
    LOGGER.info("  mean_vectors:    shape=%s min=%.4f max=%.4f", mv.shape, mv.min(), mv.max())
    LOGGER.info("  singular_values: shape=%s min=%.6f max=%.6f", sv.shape, sv.min(), sv.max())
    LOGGER.info("  quaternions:     shape=%s min=%.4f max=%.4f", qt.shape, qt.min(), qt.max())
    LOGGER.info("  colors:          shape=%s min=%.4f max=%.4f", cl.shape, cl.min(), cl.max())
    LOGGER.info("  opacities:       shape=%s min=%.4f max=%.4f", op.shape, op.min(), op.max())

    LOGGER.info("Unprojecting...")
    intrinsics = torch.tensor(
        [[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32, device=device,
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height

    gaussians = unproject_gaussians(
        gaussians_ndc, torch.eye(4, device=device), intrinsics_resized, internal_shape
    )

    # Log unprojected stats
    LOGGER.info("Unprojected stats:")
    LOGGER.info("  positions: min=%.4f max=%.4f", gaussians.mean_vectors.min(), gaussians.mean_vectors.max())
    LOGGER.info("  scales:    min=%.6f max=%.6f", gaussians.singular_values.min(), gaussians.singular_values.max())
    LOGGER.info("  opacities: min=%.4f max=%.4f", gaussians.opacities.min(), gaussians.opacities.max())

    LOGGER.info("Saving PLY to %s", args.output)
    save_ply(gaussians, f_px, (height, width), args.output)
    LOGGER.info("Done! Open this PLY in MetalSplatter SampleApp to verify rendering.")


if __name__ == "__main__":
    main()
