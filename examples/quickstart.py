"""Run a forward and backward pass without downloading a dataset."""

import torch

from apr_har import APRNet


def main() -> None:
    torch.manual_seed(7)
    model = APRNet(input_shape=(1, 128, 9), num_classes=6)
    samples = torch.randn(4, 1, 128, 9)
    logits = model(samples)
    logits.mean().backward()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"logits: {tuple(logits.shape)}")
    print(f"parameters: {parameter_count:,}")
    print(f"adaptive layers: {len(model.adaptive_layers())}")


if __name__ == "__main__":
    main()
