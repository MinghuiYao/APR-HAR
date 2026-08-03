"""Deformable-kernel comparison layers retained from the original release."""

import torch
from torch import Tensor, nn


class DKConv(nn.Module):
    """A self-contained deformable convolution baseline.

    The implementation retains the sampling behavior of the original code but
    removes unused third-party imports and replaces the deprecated module
    backward hook with parameter hooks that actually scale offset gradients.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
        modulation: bool = False,
        offset_gradient_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel_size <= 0 or stride <= 0 or padding < 0:
            raise ValueError("kernel_size/stride must be positive and padding non-negative.")
        if not 0 < offset_gradient_scale <= 1:
            raise ValueError("offset_gradient_scale must satisfy 0 < scale <= 1.")

        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.output_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=bias,
        )
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * kernel_size * kernel_size,
            kernel_size=3,
            padding=1,
            stride=stride,
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self._scale_parameter_gradients(self.offset_conv, offset_gradient_scale)

        self.modulation = modulation
        if modulation:
            self.modulation_conv = nn.Conv2d(
                in_channels,
                kernel_size * kernel_size,
                kernel_size=3,
                padding=1,
                stride=stride,
            )
            nn.init.zeros_(self.modulation_conv.weight)
            nn.init.zeros_(self.modulation_conv.bias)
            self._scale_parameter_gradients(self.modulation_conv, offset_gradient_scale)

    @staticmethod
    def _scale_parameter_gradients(module: nn.Module, scale: float) -> None:
        for parameter in module.parameters():
            parameter.register_hook(lambda gradient, factor=scale: gradient * factor)

    def forward(self, inputs: Tensor) -> Tensor:
        offsets = self.offset_conv(inputs)
        modulation = None
        if self.modulation:
            modulation = torch.sigmoid(self.modulation_conv(inputs))

        num_kernel_points = offsets.size(1) // 2
        padded_inputs = self.zero_padding(inputs) if self.padding else inputs
        points = self._sampling_points(offsets)
        points = points.permute(0, 2, 3, 1).contiguous()

        top_left = points.detach().floor()
        bottom_right = top_left + 1
        top_left = self._clip_points(top_left, padded_inputs, num_kernel_points).long()
        bottom_right = self._clip_points(bottom_right, padded_inputs, num_kernel_points).long()
        bottom_left = torch.cat(
            (top_left[..., :num_kernel_points], bottom_right[..., num_kernel_points:]),
            dim=-1,
        )
        top_right = torch.cat(
            (bottom_right[..., :num_kernel_points], top_left[..., num_kernel_points:]),
            dim=-1,
        )
        points = self._clip_points(points, padded_inputs, num_kernel_points)

        weights = self._bilinear_weights(
            points,
            top_left,
            bottom_right,
            bottom_left,
            top_right,
            num_kernel_points,
        )
        sampled = sum(
            weight.unsqueeze(1) * self._gather(padded_inputs, corner, num_kernel_points)
            for weight, corner in zip(
                weights,
                (top_left, bottom_right, bottom_left, top_right),
            )
        )

        if modulation is not None:
            modulation = modulation.permute(0, 2, 3, 1).unsqueeze(1)
            sampled = sampled * modulation

        sampled = self._reshape_sampled(sampled, self.kernel_size)
        return self.output_conv(sampled)

    def _sampling_points(self, offsets: Tensor) -> Tensor:
        _, _, height, width = offsets.shape
        num_kernel_points = offsets.size(1) // 2
        device, dtype = offsets.device, offsets.dtype
        half = (self.kernel_size - 1) // 2

        kernel_row, kernel_column = torch.meshgrid(
            torch.arange(-half, half + 1, device=device, dtype=dtype),
            torch.arange(-half, half + 1, device=device, dtype=dtype),
            indexing="ij",
        )
        relative = torch.cat((kernel_row.flatten(), kernel_column.flatten()))
        relative = relative.view(1, 2 * num_kernel_points, 1, 1)

        output_row, output_column = torch.meshgrid(
            torch.arange(1, height * self.stride + 1, self.stride, device=device, dtype=dtype),
            torch.arange(1, width * self.stride + 1, self.stride, device=device, dtype=dtype),
            indexing="ij",
        )
        output_row = output_row.reshape(1, 1, height, width).repeat(1, num_kernel_points, 1, 1)
        output_column = output_column.reshape(1, 1, height, width).repeat(
            1, num_kernel_points, 1, 1
        )
        origin = torch.cat((output_row, output_column), dim=1)
        return origin + relative + offsets

    @staticmethod
    def _clip_points(points: Tensor, inputs: Tensor, num_kernel_points: int) -> Tensor:
        rows = points[..., :num_kernel_points].clamp(0, inputs.size(2) - 1)
        columns = points[..., num_kernel_points:].clamp(0, inputs.size(3) - 1)
        return torch.cat((rows, columns), dim=-1)

    @staticmethod
    def _bilinear_weights(
        points: Tensor,
        top_left: Tensor,
        bottom_right: Tensor,
        bottom_left: Tensor,
        top_right: Tensor,
        num_kernel_points: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        row = points[..., :num_kernel_points]
        column = points[..., num_kernel_points:]

        def distance(corner: Tensor, row_sign: int, column_sign: int) -> Tensor:
            corner_row = corner[..., :num_kernel_points].type_as(points)
            corner_column = corner[..., num_kernel_points:].type_as(points)
            return (1 + row_sign * (corner_row - row)) * (
                1 + column_sign * (corner_column - column)
            )

        return (
            distance(top_left, 1, 1),
            distance(bottom_right, -1, -1),
            distance(bottom_left, 1, -1),
            distance(top_right, -1, 1),
        )

    @staticmethod
    def _gather(inputs: Tensor, points: Tensor, num_kernel_points: int) -> Tensor:
        batch, height, width, _ = points.shape
        channels = inputs.size(1)
        flat_inputs = inputs.contiguous().view(batch, channels, -1)
        indices = points[..., :num_kernel_points] * inputs.size(3) + points[..., num_kernel_points:]
        indices = indices.unsqueeze(1).expand(-1, channels, -1, -1, -1)
        indices = indices.contiguous().view(batch, channels, -1)
        return flat_inputs.gather(dim=-1, index=indices).view(
            batch, channels, height, width, num_kernel_points
        )

    @staticmethod
    def _reshape_sampled(sampled: Tensor, kernel_size: int) -> Tensor:
        batch, channels, height, width, num_kernel_points = sampled.shape
        if num_kernel_points != kernel_size**2:
            raise ValueError("The number of sampled points must equal kernel_size squared.")
        rows = [
            sampled[..., start : start + kernel_size]
            .contiguous()
            .view(batch, channels, height, width * kernel_size)
            for start in range(0, num_kernel_points, kernel_size)
        ]
        return torch.cat(rows, dim=-1).view(
            batch, channels, height * kernel_size, width * kernel_size
        )


__all__ = ["DKConv"]
