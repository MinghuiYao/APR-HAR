"""Core Adaptive Point Representation layers.

The large depthwise kernel is reconstructed from a compact set of learnable
points. Each point owns a location, radius, and per-channel coefficient. The
resulting dense kernel remains fully differentiable and can be used by a
standard :func:`torch.nn.functional.conv2d` call.
"""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _validate_positive_integer(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def relative_position_grid(kernel_size: int) -> Tensor:
    """Return normalized 2-D kernel coordinates with shape ``[1, 2, K, K]``."""
    _validate_positive_integer("kernel_size", kernel_size)
    axis = torch.zeros(1) if kernel_size == 1 else torch.linspace(-1.0, 1.0, steps=kernel_size)
    row, column = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((row, column), dim=0).unsqueeze(0)


class AdaptivePointKernel2d(nn.Module):
    """Depthwise 2-D convolution whose kernel is represented by sparse points.

    Args:
        channels: Number of input/output channels.
        kernel_size: Odd spatial extent of the reconstructed dense kernel.
        num_points: Number of learnable points used for reconstruction.
        stride: Convolution stride.
        padding: Symmetric padding. Defaults to ``kernel_size // 2``.
        bias: Whether to learn one output bias per channel.
        radius_epsilon: Positive numerical floor applied to point radii.

    Input and output use the standard ``[batch, channels, time, modalities]``
    layout. This implementation intentionally performs a depthwise operation;
    channel mixing belongs in the following pointwise projection.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        num_points: int,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
        radius_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        _validate_positive_integer("channels", channels)
        _validate_positive_integer("kernel_size", kernel_size)
        _validate_positive_integer("num_points", num_points)
        _validate_positive_integer("stride", stride)
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so that the kernel has a center point.")
        if padding is None:
            padding = kernel_size // 2
        if padding < 0:
            raise ValueError(f"padding must be non-negative, got {padding}.")
        if radius_epsilon <= 0:
            raise ValueError("radius_epsilon must be positive.")

        self.channels = channels
        self.kernel_size = kernel_size
        self.num_points = num_points
        self.stride = stride
        self.padding = padding
        self.radius_epsilon = radius_epsilon
        self.initial_radius = 4.0 / kernel_size

        self.register_buffer("kernel_coord", relative_position_grid(kernel_size))
        self.weight_coord = nn.Parameter(torch.empty(1, num_points, 2))
        self.radius = nn.Parameter(torch.empty(1, num_points, 1, 1))
        self.weights = nn.Parameter(torch.empty(1, channels, num_points))
        self.bias = nn.Parameter(torch.empty(channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize point locations, radii, and mixing coefficients."""
        nn.init.trunc_normal_(self.weight_coord, std=0.2, a=-1.0, b=1.0)
        nn.init.constant_(self.radius, self.initial_radius)
        nn.init.trunc_normal_(self.weights, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def make_kernels(self) -> Tensor:
        """Reconstruct dense depthwise kernels with shape ``[C, K, K]``."""
        grid = self.kernel_coord.flatten(start_dim=2).transpose(1, 2).unsqueeze(1)
        point_coordinates = self.weight_coord.unsqueeze(2)
        distance = (point_coordinates - grid).abs().sum(dim=-1)
        radius = self.radius.abs().flatten(start_dim=2).clamp_min(self.radius_epsilon)
        point_basis = F.relu(1.0 - distance / radius)

        kernels = torch.matmul(self.weights, point_basis.squeeze(0))
        kernels = kernels.reshape(self.channels, self.kernel_size, self.kernel_size)

        # Preserve the orientation of the original research implementation.
        return torch.flip(kernels.transpose(-1, -2), dims=(-2,))

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(
                "AdaptivePointKernel2d expects [batch, channels, time, modalities], "
                f"got shape {tuple(inputs.shape)}."
            )
        if inputs.shape[1] != self.channels:
            raise ValueError(f"Expected {self.channels} input channels, got {inputs.shape[1]}.")

        kernels = self.make_kernels().unsqueeze(1).contiguous()
        return F.conv2d(
            inputs.contiguous(),
            kernels,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.channels,
        )

    @torch.no_grad()
    def radius_clip(self, min_radius: float = 1e-3, max_radius: float = 1.0) -> None:
        """Clamp learned radii in place for compatibility with earlier training code."""
        if not 0 < min_radius <= max_radius:
            raise ValueError("Expected 0 < min_radius <= max_radius.")
        self.radius.clamp_(min_radius, max_radius)

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, kernel_size={self.kernel_size}, "
            f"num_points={self.num_points}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None}"
        )


class APRConv2d(nn.Module):
    """APR large-kernel block with a local branch and pointwise projection.

    The adaptive large-kernel and 3x3 local branches are added before the
    pointwise projection. This is important: replacing one branch with the
    other would make the adaptive representation ineffective.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 31,
        stride: int = 1,
        num_points: Optional[int] = None,
        point_divisor: int = 12,
    ) -> None:
        super().__init__()
        _validate_positive_integer("in_channels", in_channels)
        _validate_positive_integer("out_channels", out_channels)
        _validate_positive_integer("kernel_size", kernel_size)
        _validate_positive_integer("stride", stride)
        _validate_positive_integer("point_divisor", point_divisor)
        if num_points is None:
            num_points = max(1, kernel_size**2 // point_divisor)
        _validate_positive_integer("num_points", num_points)

        padding = kernel_size // 2
        self.adaptive = nn.Sequential(
            AdaptivePointKernel2d(
                channels=in_channels,
                kernel_size=kernel_size,
                num_points=num_points,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
        )
        self.local = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
        )
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.project(self.adaptive(inputs) + self.local(inputs))


# Concise aliases used in the original release.
APR = AdaptivePointKernel2d
APRConv = APRConv2d

__all__ = [
    "APR",
    "APRConv",
    "APRConv2d",
    "AdaptivePointKernel2d",
    "relative_position_grid",
]
