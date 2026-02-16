# sharp-coreml

Convert Apple's [SHARP](https://github.com/apple/ml-sharp) PyTorch model to CoreML for on-device inference on iOS and macOS.

SHARP generates 3D Gaussian Splats from a single photograph. This tool converts the PyTorch weights into a `.mlpackage` that can be loaded by CoreML.

## Prerequisites

- Python 3.10+
- macOS (required for CoreML conversion)
- ~8 GB RAM

## Setup

1. **Clone Apple's SHARP repo:**

```bash
git clone https://github.com/apple/ml-sharp.git
cd ml-sharp
pip install -e .
```

2. **Download model weights** from HuggingFace (follow instructions in Apple's README).

3. **Clone this repo:**

```bash
git clone https://github.com/jhk115/sharp-coreml.git
cd sharp-coreml
pip install -r requirements.txt
```

## Usage

### Basic conversion (Float16, ~1.2 GB)

```bash
python convert_to_coreml.py \
    --checkpoint /path/to/sharp/checkpoints/sharp.pth \
    --output sharp.mlpackage
```

### With INT8 quantization (~600 MB, minor quality loss)

```bash
python convert_to_coreml.py \
    --checkpoint /path/to/sharp/checkpoints/sharp.pth \
    --output sharp.mlpackage \
    --quantize
```

### With validation

```bash
python convert_to_coreml.py \
    --checkpoint /path/to/sharp/checkpoints/sharp.pth \
    --output sharp.mlpackage \
    --validate
```

The output `sharp.mlpackage` can be added to an Xcode project for on-device inference. See [SharpShot](https://github.com/jhk115/sharpshot) for a reference iOS/macOS app.

## Validation

```bash
python validate_conversion.py \
    --checkpoint /path/to/sharp/checkpoints/sharp.pth \
    --coreml-model sharp.mlpackage
```

## How It Works

1. Loads the SHARP `RGBGaussianPredictor` from a PyTorch checkpoint
2. Patches `nn.quantized.FloatFunctional.add()` with plain addition (required for tracing)
3. Wraps the model in a trace-friendly module (fixed 1536x1536 input)
4. Traces via `torch.jit.trace()`
5. Converts to CoreML using `coremltools` with Float16 precision
6. Optionally quantizes weights to INT8

### Model I/O

**Inputs:**
- `image`: `[1, 3, 1536, 1536]` float32 RGB normalized to [0,1]
- `disparity_factor`: `[1]` float32 — `focal_length_px / 1536`

**Outputs (all Float16):**
- `mean_vectors`: `[1, N, 3]` — positions in NDC
- `singular_values`: `[1, N, 3]` — scales
- `quaternions`: `[1, N, 4]` — rotations (w, x, y, z)
- `colors`: `[1, N, 3]` — linear RGB
- `opacities`: `[1, N]` — opacity

Where **N = 1,179,648** Gaussians for the default model.

### Important: MLMultiArray Strides

CoreML outputs `MLMultiArray` with **non-contiguous strides**. For shape `[1, N, 3]`, the actual stride is `[37748736, 32, 1]` — CoreML pads each Gaussian to 32 Float16 elements. Consumers must use stride-aware reading, not raw `dataPointer` access. See SharpShot's `toFloat32Strided()` for a reference implementation.

## License

This conversion tool is licensed under the [MIT License](LICENSE).

**Important:** The SHARP model weights are licensed under the [Apple ML Research Model License](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL), which restricts usage to **non-commercial research purposes only**. The SHARP source code is under the [Apple Software License](https://github.com/apple/ml-sharp/blob/main/LICENSE).

This project is not affiliated with or endorsed by Apple Inc.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution details.
