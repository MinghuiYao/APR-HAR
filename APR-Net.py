"""Backward-compatible entry point for the original ``APR_Net`` class."""

from apr_har.models import APRNet


class APR_Net(APRNet):
    """Compatibility wrapper around :class:`apr_har.models.APRNet`."""

    def __init__(self, train_shape, category):
        super().__init__(input_shape=train_shape, num_classes=category)


__all__ = ["APR_Net", "APRNet"]
