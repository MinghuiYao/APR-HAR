"""Compatibility imports for the original single-file APR release.

New code should import from :mod:`apr_har.layers` instead.
"""

from torch import nn

from apr_har.layers import (
    AdaptivePointKernel2d,
    APRConv2d,
    relative_position_grid,
)


class APR(AdaptivePointKernel2d):
    """Compatibility wrapper matching the original ``APR`` constructor."""

    def __init__(self, planes, kernel_size, n_points, stride, padding, groups):
        if groups != planes:
            raise ValueError("APR is depthwise and therefore requires groups == planes.")
        super().__init__(
            channels=planes,
            kernel_size=kernel_size,
            num_points=n_points,
            stride=stride,
            padding=padding,
        )


class APRConv(APRConv2d):
    """Compatibility wrapper matching the original ``APRConv`` constructor.

    The historical model passed ``groups=1`` even though APR itself is a
    depthwise operator. Both ``1`` and ``in_channels`` are accepted here; the
    maintained implementation always applies the intended depthwise APR branch.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        groups,
        n_points=None,
        n_points_divide=12,
    ):
        if groups not in (1, in_channels):
            raise ValueError("Legacy groups must be either 1 or in_channels.")
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            num_points=n_points,
            point_divisor=n_points_divide,
        )


def rel_pos(kernel_size):
    """Backward-compatible alias for :func:`relative_position_grid`."""
    return relative_position_grid(kernel_size)


def get_conv2d(
    in_channels,
    out_channels,
    kernel_size,
    stride,
    padding,
    dilation,
    groups,
    bias,
    n_points=None,
):
    """Backward-compatible convolution factory with strided APR support."""
    use_apr = (
        n_points is not None
        and in_channels == out_channels == groups
        and padding == kernel_size // 2
        and dilation == 1
    )
    if use_apr:
        return APR(
            in_channels,
            kernel_size,
            n_points,
            stride,
            padding,
            groups,
        )
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
    )


def conv_bn(
    in_channels,
    out_channels,
    kernel_size,
    stride,
    padding,
    groups,
    dilation=1,
    n_points=None,
):
    """Backward-compatible convolution and batch-normalization builder."""
    if padding is None:
        padding = kernel_size // 2
    return nn.Sequential(
        get_conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            False,
            n_points,
        ),
        nn.BatchNorm2d(out_channels),
    )


def computing_feature_map_size(dataset, stride_size, layers=3):
    """Compute the flattened feature-map size used by the legacy example."""
    input_shapes = {"har": (512, 6)}
    if dataset not in input_shapes:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {tuple(input_shapes)}.")
    height, width = input_shapes[dataset]
    for _ in range(layers):
        height = (height - 1) // stride_size[0] + 1
        width = (width - 1) // stride_size[1] + 1
    return height * width


__all__ = [
    "APR",
    "APRConv",
    "APRConv2d",
    "AdaptivePointKernel2d",
    "conv_bn",
    "computing_feature_map_size",
    "get_conv2d",
    "rel_pos",
]
