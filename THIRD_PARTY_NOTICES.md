# Third-Party Notices

This project uses or references the following third-party software:

---

## Apple SHARP (ml-sharp)

- **Repository:** https://github.com/apple/ml-sharp
- **Code License:** Apple Software License (Copyright 2025 Apple Inc.)
- **Model License:** Apple ML Research Model License (research-only, non-commercial)
- **Usage:** This tool converts the SHARP PyTorch model to CoreML format. The model architecture and weights are created by Apple.

The Apple ML Research Model License requires that model weights and derivatives are used exclusively for non-commercial research purposes.

---

## PyTorch

- **Repository:** https://github.com/pytorch/pytorch
- **License:** BSD-3-Clause
- **Usage:** Model tracing via `torch.jit.trace()`.

---

## Core ML Tools (coremltools)

- **Repository:** https://github.com/apple/coremltools
- **License:** BSD-3-Clause
- **Usage:** Converting traced PyTorch models to CoreML `.mlpackage` format.

---

## PyTorch Image Models (timm)

- **Repository:** https://github.com/huggingface/pytorch-image-models
- **License:** Apache-2.0 (Copyright 2019 Ross Wightman)
- **Usage:** Vision transformer backbone used by the SHARP model.
