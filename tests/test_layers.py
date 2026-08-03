import pytest
import torch

from apr_har.layers import AdaptivePointKernel2d, APRConv2d, relative_position_grid
from APRconv import APR, APRConv


def test_relative_position_grid_has_expected_extent() -> None:
    grid = relative_position_grid(5)
    assert grid.shape == (1, 2, 5, 5)
    assert grid.min().item() == pytest.approx(-1.0)
    assert grid.max().item() == pytest.approx(1.0)


def test_single_element_grid_is_centered() -> None:
    torch.testing.assert_close(relative_position_grid(1), torch.zeros(1, 2, 1, 1))


def test_adaptive_kernel_supports_strided_forward_and_backward() -> None:
    layer = AdaptivePointKernel2d(
        channels=4,
        kernel_size=7,
        num_points=5,
        stride=2,
    )
    inputs = torch.randn(2, 4, 33, 9, requires_grad=True)
    outputs = layer(inputs)

    assert outputs.shape == (2, 4, 17, 5)
    outputs.square().mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert layer.weight_coord.grad is not None
    assert layer.weights.grad is not None


def test_apr_block_adds_adaptive_and_local_branches() -> None:
    block = APRConv2d(4, 8, kernel_size=7, stride=2, num_points=5).eval()
    inputs = torch.randn(2, 4, 31, 9)

    with torch.no_grad():
        expected = block.project(block.adaptive(inputs) + block.local(inputs))
        actual = block(inputs)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kernel_size", [0, 2, 4])
def test_adaptive_kernel_rejects_invalid_kernel_sizes(kernel_size: int) -> None:
    with pytest.raises(ValueError):
        AdaptivePointKernel2d(2, kernel_size, 3)


def test_adaptive_kernel_validates_input_channels() -> None:
    layer = AdaptivePointKernel2d(3, kernel_size=5, num_points=3)
    with pytest.raises(ValueError, match="Expected 3 input channels"):
        layer(torch.randn(1, 2, 16, 6))


def test_legacy_constructors_keep_their_positional_contract() -> None:
    layer = APR(4, 7, 5, 2, 3, 4)
    block = APRConv(4, 8, 7, 2, 1, n_points=5)
    inputs = torch.randn(2, 4, 31, 9)

    assert layer(inputs).shape == (2, 4, 16, 5)
    assert block(inputs).shape == (2, 8, 16, 5)
