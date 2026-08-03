"""Reference classifier for the deformable-kernel comparison baseline."""

from torch import Tensor, nn

from apr_har.baselines import DKConv


class DKNet(nn.Module):
    """Three-stage DK baseline using the same classifier head as APRNet."""

    def __init__(self, input_shape, num_classes):
        super().__init__()
        if len(input_shape) < 2:
            raise ValueError("input_shape must include temporal and modality dimensions.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.num_modalities = int(input_shape[-1])
        self.features = nn.Sequential(
            DKConv(1, 64, kernel_size=5, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            DKConv(64, 128, kernel_size=5, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            DKConv(128, 256, kernel_size=5, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, self.num_modalities))
        self.classifier = nn.Linear(256 * self.num_modalities, num_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.pool(self.features(inputs)).flatten(start_dim=1)
        return self.classifier(features)


class DK_Net(DKNet):
    """Backward-compatible name and constructor from the original release."""

    def __init__(self, train_shape, category):
        super().__init__(input_shape=train_shape, num_classes=category)


__all__ = ["DKNet", "DK_Net"]
