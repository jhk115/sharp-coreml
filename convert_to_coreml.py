#!/usr/bin/env python3
"""Convert Apple SHARP PyTorch model to CoreML .mlpackage.

Usage:
    pip install -r requirements.txt
    python convert_to_coreml.py [--checkpoint path/to/sharp.pt] [--output sharp.mlpackage]

If no checkpoint is provided, the default model is downloaded from HuggingFace.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add ml-sharp-main/src to path so we can import sharp modules.
SHARP_SRC = Path(__file__).resolve().parent.parent / "ml-sharp-main" / "src"
sys.path.insert(0, str(SHARP_SRC))

from sharp.models import PredictorParams, RGBGaussianPredictor, create_predictor

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"

# ---------------------------------------------------------------------------
# 1. Wrapper that flattens NamedTuple / dict I/O for tracing
# ---------------------------------------------------------------------------

class SHARPCoreMLWrapper(nn.Module):
    """Wraps RGBGaussianPredictor so inputs/outputs are plain tensors.

    Input:
        image:            [1, 3, 1536, 1536]  float32 in [0, 1]
        disparity_factor: [1]                  float32 (f_px / image_width)

    Output (all float32):
        mean_vectors:   [1, N, 3]
        singular_values:[1, N, 3]
        quaternions:    [1, N, 4]
        colors:         [1, N, 3]
        opacities:      [1, N]
    """

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, image: torch.Tensor, disparity_factor: torch.Tensor):
        gaussians = self.predictor(image, disparity_factor, depth=None)
        return (
            gaussians.mean_vectors,
            gaussians.singular_values,
            gaussians.quaternions,
            gaussians.colors,
            gaussians.opacities,
        )


# ---------------------------------------------------------------------------
# 2. Pre-computed constants for fixed 1536x1536 input, batch_size=1
#
# The original split/merge use int(), math.ceil(), math.sqrt() on tensor
# shapes. These become 'int' ops in the traced graph that coremltools
# cannot convert. We replace them with pure-tensor functions that use only
# hardcoded Python ints.
# ---------------------------------------------------------------------------

# For 1536x1536 input, patch_size=384:
#   x0 (1536): overlap=0.25, stride=288, steps=5  -> 25 patches
#   x1 (768):  overlap=0.50, stride=192, steps=3  ->  9 patches
#   x2 (384):  1x1                                 ->  1 patch
# batch_size = 1
_BATCH_SIZE = 1
_PATCH_SIZE = 384
_X0_STRIDE = 288   # int(384 * 0.75)
_X0_STEPS = 5
_X0_TILES = 25     # 5 * 5
_X1_STRIDE = 192   # int(384 * 0.50)
_X1_STEPS = 3
_X1_TILES = 9      # 3 * 3
_X2_TILES = 1
_TOTAL_TILES = 35  # 25 + 9 + 1
_PADDING_OVERLAP = 3
_PADDING_NO_OVERLAP = 0

# No-overlap variant:
#   x0 (1536): overlap=0.0, stride=384, steps=4  -> 16 patches
#   x1 (768):  overlap=0.0, stride=384, steps=2  ->  4 patches
_X0_NO_OVL_STRIDE = 384
_X0_NO_OVL_STEPS = 4
_X0_NO_OVL_TILES = 16
_X1_NO_OVL_STRIDE = 384
_X1_NO_OVL_STEPS = 2
_X1_NO_OVL_TILES = 4


def _split_fixed(image: torch.Tensor, patch_stride: int, patch_size: int, steps: int):
    """Split image into patches using only Python-int loop bounds."""
    patches = []
    for j in range(steps):
        j0 = j * patch_stride
        for i in range(steps):
            i0 = i * patch_stride
            patches.append(image[..., j0 : j0 + patch_size, i0 : i0 + patch_size])
    return torch.cat(patches, dim=0)


def _merge_fixed(patches: torch.Tensor, batch_size: int, padding: int, steps: int):
    """Merge patches back into an image using only Python-int loop bounds."""
    idx = 0
    rows = []
    for j in range(steps):
        cols = []
        for i in range(steps):
            p = patches[batch_size * idx : batch_size * (idx + 1)]
            if padding != 0:
                if j != 0:
                    p = p[..., padding:, :]
                if i != 0:
                    p = p[..., :, padding:]
                if j != steps - 1:
                    p = p[..., :-padding, :]
                if i != steps - 1:
                    p = p[..., :, :-padding]
            cols.append(p)
            idx += 1
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


# ---------------------------------------------------------------------------
# 2b. Monkey-patches needed to make model traceable
# ---------------------------------------------------------------------------

def patch_vit_forward_for_tracing():
    """Patch TimmViT.forward to return a list instead of (tensor, dict).

    The original returns (features, {layer_id: tensor, ...}).
    After patching it returns (features, [intermediate_tensors...]).
    """
    from sharp.models.encoders.vit_encoder import TimmViT

    def _patched_forward(self, input_tensor):
        intermediate_list = []
        ids_set = set(self.intermediate_features_ids or [])

        x = self.patch_embed(input_tensor)
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in ids_set:
                intermediate_list.append(x)
        x = self.norm(x)
        x = self.reshape_feature(x)

        return (x, intermediate_list)

    TimmViT.forward = _patched_forward


def patch_spn_forward_for_tracing():
    """Rewrite SPN forward with hardcoded split/merge constants.

    Eliminates all int()/math.ceil()/math.sqrt() calls on tensor shapes.
    """
    from sharp.models.encoders.spn_encoder import SlidingPyramidNetwork

    def _patched_forward(self, x):
        # x: [1, 3, 1536, 1536]
        x0, x1, x2 = self._create_pyramid(x)

        if self.use_patch_overlap:
            x0_patches = _split_fixed(x0, _X0_STRIDE, _PATCH_SIZE, _X0_STEPS)
            x1_patches = _split_fixed(x1, _X1_STRIDE, _PATCH_SIZE, _X1_STEPS)
            x2_patches = x2
            padding = _PADDING_OVERLAP
            x0_tiles = _X0_TILES
            x1_tiles = _X1_TILES
            x0_steps = _X0_STEPS
            x1_steps = _X1_STEPS
        else:
            x0_patches = _split_fixed(x0, _X0_NO_OVL_STRIDE, _PATCH_SIZE, _X0_NO_OVL_STEPS)
            x1_patches = _split_fixed(x1, _X1_NO_OVL_STRIDE, _PATCH_SIZE, _X1_NO_OVL_STEPS)
            x2_patches = x2
            padding = _PADDING_NO_OVERLAP
            x0_tiles = _X0_NO_OVL_TILES
            x1_tiles = _X1_NO_OVL_TILES
            x0_steps = _X0_NO_OVL_STEPS
            x1_steps = _X1_NO_OVL_STEPS

        x_pyramid_patches = torch.cat(
            (x0_patches, x1_patches, x2_patches), dim=0,
        )

        # ViT returns (features, [intermediate_tensors...])
        x_pyramid_encodings, patch_intermediate_features = self.patch_encoder(x_pyramid_patches)

        # Reshape and merge latent features (from intermediate ViT layers)
        x_latent0_encodings = self.patch_encoder.reshape_feature(
            patch_intermediate_features[0]
        )
        x_latent0_features = _merge_fixed(
            x_latent0_encodings[: _BATCH_SIZE * x0_tiles],
            batch_size=_BATCH_SIZE,
            padding=padding,
            steps=x0_steps,
        )

        x_latent1_encodings = self.patch_encoder.reshape_feature(
            patch_intermediate_features[1]
        )
        x_latent1_features = _merge_fixed(
            x_latent1_encodings[: _BATCH_SIZE * x0_tiles],
            batch_size=_BATCH_SIZE,
            padding=padding,
            steps=x0_steps,
        )

        # Split pyramid encodings back using hardcoded tile counts
        x0_encodings = x_pyramid_encodings[: x0_tiles]
        x1_encodings = x_pyramid_encodings[x0_tiles : x0_tiles + x1_tiles]
        x2_encodings = x_pyramid_encodings[x0_tiles + x1_tiles :]

        x0_features = _merge_fixed(x0_encodings, _BATCH_SIZE, padding, x0_steps)
        x1_features = _merge_fixed(x1_encodings, _BATCH_SIZE, 2 * padding, x1_steps)
        x2_features = x2_encodings

        # Image encoder on lowest resolution
        x_lowres_features, _ = self.image_encoder(x2_patches)

        # Upsample all feature maps (no grad checkpointing during inference)
        x_latent0_features = self.upsample_latent0(x_latent0_features)
        x_latent1_features = self.upsample_latent1(x_latent1_features)
        x0_features = self.upsample0(x0_features)
        x1_features = self.upsample1(x1_features)
        x2_features = self.upsample2(x2_features)
        x_lowres_features = self.upsample_lowres(x_lowres_features)
        x_lowres_features = self.fuse_lowres(
            torch.cat((x2_features, x_lowres_features), dim=1)
        )

        return [
            x_latent0_features,
            x_latent1_features,
            x0_features,
            x1_features,
            x_lowres_features,
        ]

    SlidingPyramidNetwork.forward = _patched_forward


def patch_monodepth_adaptor_for_tracing():
    """Patch MonodepthWithEncodingAdaptor to work with list-based intermediate features."""
    from sharp.models.monodepth import MonodepthWithEncodingAdaptor, MonodepthOutput

    def _patched_forward(self, image):
        inputs = self.monodepth_predictor.normalizer(image)
        encoder_output = self.monodepth_predictor.encoder(inputs)

        # dims_encoder is a Python list; len() is a Python int
        num_encoder_features = len(self.monodepth_predictor.encoder.dims_encoder)
        encoder_features = encoder_output[:num_encoder_features]

        decoder_features = self.monodepth_predictor.decoder(encoder_features)
        disparity = self.monodepth_predictor.head(decoder_features)

        if self.num_monodepth_layers == 2 and self.sorting_monodepth:
            first_layer_disparity = disparity.max(dim=1, keepdims=True).values
            second_layer_disparity = disparity.min(dim=1, keepdims=True).values
            disparity = torch.cat([first_layer_disparity, second_layer_disparity], dim=1)

        output_features: list[torch.Tensor] = []
        if self.return_encoder_features:
            output_features.extend(encoder_features)
        if self.return_decoder_features:
            output_features.append(decoder_features)

        return MonodepthOutput(
            disparity=disparity,
            encoder_features=encoder_features,
            decoder_features=decoder_features,
            output_features=output_features,
            intermediate_features=[],
        )

    MonodepthWithEncodingAdaptor.forward = _patched_forward


def patch_feature_fusion_block():
    """Replace nn.quantized.FloatFunctional.add() with plain addition."""
    from sharp.models.blocks import FeatureFusionBlock2d

    def _patched_forward(self, x0, x1=None):
        x = x0
        if x1 is not None:
            res = self.resnet1(x1)
            x = x + res
        x = self.resnet2(x)
        x = self.deconv(x)
        x = self.out_conv(x)
        return x

    FeatureFusionBlock2d.forward = _patched_forward


def patch_depth_alignment_for_inference():
    """Force DepthAlignment to always take the depth=None (identity) path."""
    from sharp.models.predictor import DepthAlignment

    def _patched_forward(self, monodepth, depth, depth_decoder_features=None):
        depth_alignment_map = torch.ones_like(monodepth)
        return monodepth, depth_alignment_map

    DepthAlignment.forward = _patched_forward


def patch_initializer_for_tracing():
    """Patch MultiLayerInitializer to avoid int()/arange on traced tensor shapes.

    Pre-compute grid coordinates and sizes from known constants:
    - Monodepth output for 1536x1536 input: [1, 2, 1536, 1536]
    - Initializer stride=2 -> base_height=base_width=768
    """
    from sharp.models.initializer import (
        MultiLayerInitializer,
        GaussianBaseValues,
        InitializerOutput,
        _rescale_depth,
    )

    def _patched_forward(self, image, depth):
        image = image.contiguous()
        depth = depth.contiguous()
        device = depth.device

        # Use Python ints derived from the known input resolution (1536x1536).
        # depth shape: [B, C, 1536, 1536], stride=2 -> base 768x768
        batch_size = 1  # hardcoded for tracing
        image_height = 1536
        image_width = 1536
        base_height = image_height // self.stride  # 768
        base_width = image_width // self.stride     # 768

        global_scale = None
        if self.normalize_depth:
            depth, depth_factor = _rescale_depth(depth)
            global_scale = 1.0 / depth_factor

        # --- disparity layers (surface init from depth) ---
        def _surface_layer_min(d):
            disp = 1.0 / d
            disp = torch.max_pool2d(disp, self.stride, self.stride)
            return disp[:, :, None, :, :]

        def _surface_layer_max(d):
            disp = 1.0 / d
            disp = -torch.max_pool2d(-disp, self.stride, self.stride)
            return disp[:, :, None, :, :]

        # First layer
        if self.first_layer_depth_option == "surface_min":
            first_disp = _surface_layer_min(depth[:, 0:1])
        elif self.first_layer_depth_option == "surface_max":
            first_disp = _surface_layer_max(depth[:, 0:1])
        else:
            base_disp = torch.linspace(1.0 / self.base_depth, 0.0, 2, device=device)
            first_disp = base_disp[None, None, :1, None, None].expand(
                batch_size, 1, 1, base_height, base_width
            )

        if self.num_layers == 1:
            disparity = first_disp
        else:
            following_depth = depth if depth.shape[1] == 1 else depth[:, 1:]
            if self.rest_layer_depth_option == "surface_min":
                following_disp = _surface_layer_min(following_depth)
            elif self.rest_layer_depth_option == "surface_max":
                following_disp = _surface_layer_max(following_depth)
            else:
                base_disp = torch.linspace(1.0 / self.base_depth, 0.0, 2, device=device)
                following_disp = base_disp[None, None, :1, None, None].expand(
                    batch_size, 1, 1, base_height, base_width
                )
            disparity = torch.cat([first_disp, following_disp], dim=2)

        # --- base XY grid (use Python int constants for arange) ---
        stride = self.stride
        xx = torch.arange(0.5 * stride, image_width, stride, device=device)
        yy = torch.arange(0.5 * stride, image_height, stride, device=device)
        xx = 2.0 * xx / float(image_width) - 1.0
        yy = 2.0 * yy / float(image_height) - 1.0
        xx, yy = torch.meshgrid(xx, yy, indexing="xy")
        base_x_ndc = xx[None, None, None].expand(batch_size, 1, self.num_layers, base_height, base_width)
        base_y_ndc = yy[None, None, None].expand(batch_size, 1, self.num_layers, base_height, base_width)

        # --- base scales ---
        disparity_scale_factor = 2.0 * self.scale_factor * stride / float(image_width)
        inv_disp = torch.ones_like(disparity) / disparity
        base_scales = inv_disp * disparity_scale_factor

        base_quaternions = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
        base_quaternions = base_quaternions[None, :, None, None, None]

        base_opacities = torch.tensor([min(1.0 / self.num_layers, 0.5)], device=device)

        # --- base colors ---
        base_colors = torch.full(
            (batch_size, 3, self.num_layers, base_height, base_width),
            0.5, device=device,
        )
        if self.color_option == "first_layer":
            base_colors[:, :, 0] = torch.nn.functional.avg_pool2d(image, stride, stride)
        elif self.color_option == "all_layers":
            temp = torch.nn.functional.avg_pool2d(image, stride, stride)
            base_colors = temp[:, :, None, :, :].expand(
                batch_size, 3, self.num_layers, base_height, base_width
            ).contiguous()

        # --- feature input ---
        if self.feature_input_stop_grad:
            img_det = image.detach()
            dep_det = depth.detach()
        else:
            img_det = image
            dep_det = depth
        norm_disp = self.disparity_factor / dep_det
        features_in = torch.cat([img_det, norm_disp], dim=1)
        features_in = 2.0 * features_in - 1.0

        base_gaussians = GaussianBaseValues(
            mean_x_ndc=base_x_ndc,
            mean_y_ndc=base_y_ndc,
            mean_inverse_z_ndc=disparity,
            scales=base_scales,
            quaternions=base_quaternions,
            colors=base_colors,
            opacities=base_opacities,
        )

        return InitializerOutput(
            gaussian_base_values=base_gaussians,
            feature_input=features_in,
            global_scale=global_scale,
        )

    MultiLayerInitializer.forward = _patched_forward


def apply_all_patches():
    """Apply all monkey-patches needed for tracing."""
    patch_vit_forward_for_tracing()
    patch_spn_forward_for_tracing()
    patch_monodepth_adaptor_for_tracing()
    patch_feature_fusion_block()
    patch_depth_alignment_for_inference()
    patch_initializer_for_tracing()
    LOGGER.info("All tracing patches applied.")


# ---------------------------------------------------------------------------
# 3. Load model
# ---------------------------------------------------------------------------

def load_sharp_model(checkpoint_path: Path | None, device: str = "cpu") -> RGBGaussianPredictor:
    """Load SHARP predictor from checkpoint or download default."""
    if checkpoint_path is None:
        LOGGER.info("Downloading default model from %s", DEFAULT_MODEL_URL)
        state_dict = torch.hub.load_state_dict_from_url(
            DEFAULT_MODEL_URL, progress=True, map_location=device
        )
    else:
        LOGGER.info("Loading checkpoint from %s", checkpoint_path)
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)

    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    predictor.to(device)
    return predictor


# ---------------------------------------------------------------------------
# 4. Trace and convert
# ---------------------------------------------------------------------------

def trace_model(wrapper: SHARPCoreMLWrapper, device: str = "cpu") -> torch.jit.ScriptModule:
    """Trace the wrapped model with dummy inputs."""
    LOGGER.info("Tracing model with dummy inputs...")
    dummy_image = torch.randn(1, 3, 1536, 1536, device=device)
    dummy_disparity = torch.tensor([0.5], device=device)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy_image, dummy_disparity))

    LOGGER.info("Tracing complete.")
    return traced


def convert_to_coreml(
    traced_model: torch.jit.ScriptModule,
    output_path: Path,
    quantize: bool = False,
):
    """Convert traced PyTorch model to CoreML .mlpackage."""
    import coremltools as ct

    LOGGER.info("Converting to CoreML...")

    image_input = ct.TensorType(
        name="image",
        shape=(1, 3, 1536, 1536),
        dtype=np.float32,
    )
    disparity_input = ct.TensorType(
        name="disparity_factor",
        shape=(1,),
        dtype=np.float32,
    )

    mlmodel = ct.convert(
        traced_model,
        inputs=[image_input, disparity_input],
        outputs=[
            ct.TensorType(name="mean_vectors"),
            ct.TensorType(name="singular_values"),
            ct.TensorType(name="quaternions"),
            ct.TensorType(name="colors"),
            ct.TensorType(name="opacities"),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
        convert_to="mlprogram",
    )

    if quantize:
        LOGGER.info("Quantizing weights to INT8...")
        import coremltools.optimize.coreml as cto

        op_config = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
        )
        config = cto.OptimizationConfig(global_config=op_config)
        mlmodel = cto.linear_quantize_weights(mlmodel, config)
        LOGGER.info("Quantization complete.")

    LOGGER.info("Saving CoreML model to %s", output_path)
    mlmodel.save(str(output_path))
    LOGGER.info("Done! Model saved to %s", output_path)
    return mlmodel


# ---------------------------------------------------------------------------
# 5. Validation
# ---------------------------------------------------------------------------

def validate(
    wrapper: SHARPCoreMLWrapper,
    output_path: Path,
    device: str = "cpu",
):
    """Validate CoreML output matches PyTorch reference."""
    import coremltools as ct

    LOGGER.info("Validating CoreML model against PyTorch...")
    mlmodel = ct.models.MLModel(str(output_path))

    dummy_image = torch.randn(1, 3, 1536, 1536, device=device)
    dummy_disparity = torch.tensor([0.5], device=device)

    with torch.no_grad():
        pt_outputs = wrapper(dummy_image, dummy_disparity)

    coreml_inputs = {
        "image": dummy_image.cpu().numpy(),
        "disparity_factor": dummy_disparity.cpu().numpy(),
    }
    coreml_outputs = mlmodel.predict(coreml_inputs)

    output_names = ["mean_vectors", "singular_values", "quaternions", "colors", "opacities"]
    for name, pt_tensor in zip(output_names, pt_outputs):
        pt_np = pt_tensor.cpu().numpy()
        cm_np = coreml_outputs[name]
        max_diff = np.max(np.abs(pt_np - cm_np))
        mean_diff = np.mean(np.abs(pt_np - cm_np))
        LOGGER.info("  %s: max_diff=%.6f  mean_diff=%.6f", name, max_diff, mean_diff)
        if max_diff > 0.05:
            LOGGER.warning("  WARNING: large difference for %s!", name)

    LOGGER.info("Validation complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Convert SHARP to CoreML")
    parser.add_argument(
        "-c", "--checkpoint", type=Path, default=None,
        help="Path to .pt checkpoint. Downloads default if omitted.",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("sharp.mlpackage"),
        help="Output .mlpackage path.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for tracing (cpu recommended for conversion).",
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Run validation after conversion.",
    )
    parser.add_argument(
        "--quantize", action="store_true",
        help="Quantize weights to INT8 (~2x faster, ~50%% smaller, minor quality loss).",
    )
    args = parser.parse_args()

    # Step 1: Apply patches before loading model
    apply_all_patches()

    # Step 2: Load model
    predictor = load_sharp_model(args.checkpoint, device=args.device)

    # Step 3: Wrap
    wrapper = SHARPCoreMLWrapper(predictor)
    wrapper.eval()

    # Step 4: Trace
    traced = trace_model(wrapper, device=args.device)

    # Step 5: Convert (and optionally quantize)
    convert_to_coreml(traced, args.output, quantize=args.quantize)

    # Step 6: Optionally validate
    if args.validate:
        validate(wrapper, args.output, device=args.device)


if __name__ == "__main__":
    main()
