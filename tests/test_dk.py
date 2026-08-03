import torch

from apr_har.baselines import DKConv


def test_dk_conv_forward_and_backward() -> None:
    layer = DKConv(2, 4, kernel_size=3, stride=2, padding=1, modulation=True)
    inputs = torch.randn(2, 2, 32, 8, requires_grad=True)
    outputs = layer(inputs)

    assert outputs.shape == (2, 4, 16, 4)
    outputs.mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert layer.offset_conv.weight.grad is not None
