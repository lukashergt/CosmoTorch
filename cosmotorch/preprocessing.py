from typing import Literal

import torch
from torch import Tensor, nn

ArchiveFormat = Literal["linear", "log10"]


class DataTransform(nn.Module):
    """Apply fixed standardization statistics fitted to training data."""

    def __init__(self, mean: Tensor | float = 0.0, std: Tensor | float = 1.0):
        super().__init__()
        mean = torch.as_tensor(mean)
        std = torch.as_tensor(std)
        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape.")
        if not mean.isfinite().all() or not std.isfinite().all():
            raise ValueError("mean and std must be finite.")
        if (std <= 0).any():
            raise ValueError("std must be positive for every feature.")

        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone())

    @torch.no_grad()
    def set_mean_std_from_data(self, values: Tensor, training_indices: Tensor) -> None:
        """Store the mean and std across the selected training samples.

        Compute the mean and std across all training samples, but only one
        parameter/multipole/etc. at a time in order to save memory by avoiding to copy
        the full training tensor.
        """
        mean = values.new_empty(values.shape[1])
        std = torch.empty_like(mean)
        for col in range(values.shape[1]):
            std[col], mean[col] = torch.std_mean(values[training_indices, col], correction=0)
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("Scaling requires a finite mean and a finite, positive std.")
        self.mean, self.std = mean, std

    @torch.no_grad()
    def standardize_(self, values: Tensor, *, training_indices: Tensor | None = None) -> Tensor:
        """Standardize all supplied samples in place.

        If given, use training_indices to compute and store the mean and std
        first. Otherwise, use the stored mean and std.
        """
        if training_indices is not None:
            self.set_mean_std_from_data(values, training_indices)
        return values.sub_(self.mean).div_(self.std)

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def inverse(self, x: Tensor) -> Tensor:
        """Convert standardized values back to their original scale."""
        return x * self.std + self.mean
