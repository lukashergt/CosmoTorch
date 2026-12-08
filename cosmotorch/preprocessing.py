from typing import Literal, Self

import torch
from torch import Tensor, nn

ArchiveFormat = Literal["linear", "log10"]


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

    @classmethod
    @torch.no_grad()
    def from_data(cls, training_tensor: Tensor, dim: int = 0) -> Self:
        """Create a scaler by fitting statistics along the first dimension.

        The first dimension indexes training samples. The standard deviation
        is computed with correction=0.
        """
        if training_tensor.ndim == 0 or training_tensor.numel() == 0:
            raise ValueError("training_tensor must be nonempty and have a"
                             "sample dimension.")
        std, mean = torch.std_mean(training_tensor, dim=dim, correction=0)
        return cls(mean=mean, std=std)

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def inverse(self, x: Tensor) -> Tensor:
        """Convert standardized values back to their original scale."""
        return x * self.std + self.mean
