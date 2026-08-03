"""Reference APR network for sensor-based human activity recognition."""

from collections.abc import Sequence
from typing import Optional

from torch import Tensor, nn

from .layers import AdaptivePointKernel2d, APRConv2d


class APRNet(nn.Module):
    """Three-stage APR classifier.

    Args:
        input_shape: Shape of one sample. Only the final modality dimension is
            used by the classifier head; e.g. ``(1, 128, 9)``.
        num_classes: Number of activity classes.
        channels: Output width of each APR stage.
        kernel_size: Large-kernel size shared by all stages.
        num_points: Optional number of adaptive points per stage. When omitted,
            each stage uses ``max(1, kernel_size**2 // 12)`` points.
        strides: Spatial stride of each stage.
        dropout: Dropout probability before the linear classifier.

    Input tensors must have shape ``[batch, 1, time, modalities]``.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        num_classes: int,
        channels: tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 31,
        num_points: Optional[int] = None,
        strides: tuple[int, ...] = (2, 2, 2),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(input_shape) < 2:
            raise ValueError("input_shape must include temporal and modality dimensions.")
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if len(channels) == 0 or len(channels) != len(strides):
            raise ValueError("channels and strides must be non-empty and have equal length.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must satisfy 0 <= dropout < 1.")

        self.input_shape = tuple(int(value) for value in input_shape)
        self.num_modalities = self.input_shape[-1]
        self.num_classes = num_classes

        stages = []
        current_channels = 1
        for output_channels, stride in zip(channels, strides):
            stages.extend(
                [
                    APRConv2d(
                        in_channels=current_channels,
                        out_channels=output_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        num_points=num_points,
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
            current_channels = output_channels

        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, self.num_modalities))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(current_channels * self.num_modalities, num_classes)

    def forward_features(self, inputs: Tensor) -> Tensor:
        """Return the final spatial feature map before classifier pooling."""
        self._validate_input(inputs)
        return self.features(inputs)

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.forward_features(inputs)
        features = self.pool(features).flatten(start_dim=1)
        return self.classifier(self.dropout(features))

    def _validate_input(self, inputs: Tensor) -> None:
        if inputs.ndim != 4:
            raise ValueError(
                f"APRNet expects [batch, 1, time, modalities], got shape {tuple(inputs.shape)}."
            )
        if inputs.shape[1] != 1:
            raise ValueError(f"APRNet expects one input channel, got {inputs.shape[1]}.")
        if inputs.shape[-1] != self.num_modalities:
            raise ValueError(
                f"APRNet was configured for {self.num_modalities} modalities, "
                f"got {inputs.shape[-1]}."
            )

    def adaptive_layers(self) -> tuple[AdaptivePointKernel2d, ...]:
        """Return all adaptive layers, useful for analysis and visualization."""
        return tuple(
            module for module in self.modules() if isinstance(module, AdaptivePointKernel2d)
        )


# Backward-compatible class name used by the original root-level script.
APR_Net = APRNet

__all__ = ["APRNet", "APR_Net"]
