from torch import Tensor, nn


class StandardScaler(nn.Module):
    """Apply fixed standardization statistics fitted to training data."""

    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape.")
        if not mean.isfinite().all() or not std.isfinite().all():
            raise ValueError("mean and std must be finite.")
        if (std <= 0).any():
            raise ValueError("std must be positive for every feature.")

        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def inverse(self, x: Tensor) -> Tensor:
        """Convert standardized values back to their original scale."""
        return x * self.std + self.mean
