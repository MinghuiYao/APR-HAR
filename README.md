# APR-HAR

[![CI](https://github.com/MinghuiYao/APR-HAR/actions/workflows/ci.yml/badge.svg)](https://github.com/MinghuiYao/APR-HAR/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-EE4C2C.svg)](https://pytorch.org/)

Reference implementation of **Beyond Grids: Scaling up Continuous Kernels via
Adaptive Point Representations for Sensor-Based Human Activity Recognition**.

![Overview of the Adaptive Point Representation](APR.png)

APR reconstructs a large depthwise convolutional kernel from a compact set of
learnable points. Each point learns its location, support radius, and
channel-specific coefficient. The representation therefore decouples the
number of learned parameters from the dense spatial area of the large kernel.

## What is included

- A reusable `AdaptivePointKernel2d` PyTorch layer.
- An `APRConv2d` block that combines adaptive large-context and local 3x3 branches.
- A three-stage `APRNet` classifier for sensor tensors.
- Shape, gradient, branch-composition, and strided-APR regression tests.
- An installable Python package and continuous-integration workflow.

The current release is a **model implementation**, not yet a complete artifact
for reproducing every reported experiment. Dataset preprocessing, split files,
training configurations, checkpoints, and final result tables are not present
in the original release. The exact status and the remaining artifact checklist
are documented in [Reproducibility](docs/reproducibility.md).

## Installation

Create an isolated Python 3.9+ environment, then install the repository:

```bash
git clone https://github.com/MinghuiYao/APR-HAR.git
cd APR-HAR
python -m pip install --upgrade pip
python -m pip install -e .
```

For tests and linting:

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Quick start

APR-HAR expects sensor windows in `[batch, channel, time, modalities]` order.
The reference classifier uses one input channel.

```python
import torch

from apr_har import APRNet

model = APRNet(
    input_shape=(1, 128, 9),  # channel, time, modalities
    num_classes=6,
    kernel_size=31,
)

windows = torch.randn(8, 1, 128, 9)
logits = model(windows)
print(logits.shape)  # torch.Size([8, 6])
```

Run the self-contained smoke example with:

```bash
python examples/quickstart.py
```

## Core API

```python
from apr_har import APRConv2d, AdaptivePointKernel2d

adaptive_kernel = AdaptivePointKernel2d(
    channels=64,
    kernel_size=31,
    num_points=80,
    stride=2,
)

block = APRConv2d(
    in_channels=64,
    out_channels=128,
    kernel_size=31,
    stride=2,
)
```

`APRConv2d` adds the adaptive large-kernel branch to a local depthwise 3x3
branch before its pointwise projection. Strided stages still use the adaptive
operator; the test suite checks both properties explicitly.

## Repository layout

```text
APR-HAR/
├── src/apr_har/          # maintained package: layers and models
├── tests/                # correctness and regression tests
├── examples/             # dataset-free smoke example
├── docs/                 # reproducibility notes
├── APRconv.py            # compatibility import for the original release
└── APR-Net.py            # compatibility wrapper for APR_Net
```

The original `APRconv.py` and `APR-Net.py` entry points remain available for
existing users. New projects should import the `apr_har` package.

## Reproducibility and reporting

When extending this repository with experimental results, report at minimum:

- dataset version, download source, subject split, window length, overlap, and normalization;
- all random seeds and the aggregation rule across runs;
- optimizer, scheduler, batch size, epoch budget, and early-stopping policy;
- macro-F1 and accuracy with mean and standard deviation;
- parameter count, FLOPs or MACs under a stated convention, and measured latency;
- the exact commit hash and environment used for each table.

See [docs/reproducibility.md](docs/reproducibility.md) for a publication-oriented
checklist and recommended command structure.

## Citation

Until archival publication metadata is available, cite the software artifact:

```bibtex
@software{yao_apr_har_2024,
  author  = {Yao, Minghui},
  title   = {APR-HAR: Adaptive Point Representations for Sensor-Based Human Activity Recognition},
  year    = {2024},
  url     = {https://github.com/MinghuiYao/APR-HAR}
}
```

Machine-readable metadata is provided in [CITATION.cff](CITATION.cff).

## Contributing

Bug reports and focused pull requests are welcome. Please read
[CONTRIBUTING.md](CONTRIBUTING.md) before submitting a change.

## License status

No open-source license has been declared for this repository. Unless a license
is added by the copyright holder, the code remains available for inspection but
does not grant general permission to copy, modify, or redistribute it.
