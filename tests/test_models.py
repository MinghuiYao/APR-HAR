import pytest
import torch

from apr_har.layers import AdaptivePointKernel2d
from apr_har.models import APRNet


def test_apr_net_produces_class_logits_and_gradients() -> None:
    model = APRNet(
        input_shape=(1, 64, 6),
        num_classes=12,
        channels=(8, 16, 24),
        kernel_size=7,
        num_points=5,
    )
    inputs = torch.randn(2, 1, 64, 6)
    outputs = model(inputs)

    assert outputs.shape == (2, 12)
    outputs.mean().backward()
    assert model.classifier.weight.grad is not None


def test_every_apr_net_stage_uses_the_adaptive_operator() -> None:
    model = APRNet(
        input_shape=(1, 64, 6),
        num_classes=6,
        channels=(8, 16, 24),
        kernel_size=7,
        num_points=5,
        strides=(2, 2, 2),
    )

    layers = model.adaptive_layers()
    assert len(layers) == 3
    assert all(isinstance(layer, AdaptivePointKernel2d) for layer in layers)
    assert all(layer.stride == 2 for layer in layers)


def test_apr_net_rejects_modality_mismatch() -> None:
    model = APRNet(
        input_shape=(1, 64, 6),
        num_classes=6,
        channels=(4,),
        kernel_size=5,
        num_points=3,
        strides=(1,),
    )
    with pytest.raises(ValueError, match="configured for 6 modalities"):
        model(torch.randn(2, 1, 64, 9))
