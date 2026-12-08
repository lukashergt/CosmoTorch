from typing import Literal

from numpy.typing import ArrayLike

import torch
from torch import Tensor, nn

ArchiveFormat = Literal["linear", "log10"]
TrainingFormat = Literal["linear", "log10"]


class DataTransform(nn.Module):
    """Prepare values for training.

    For cosmological parameters, the default transform just subtracts
    the training mean and divides by the training standard deviation.

    For targets, archive_to_training_() applies target_factor and writes the
    result in training_format.
    For example for a TT power spectrum, this can take stored log10 C_ell
    values to log10 D_ell values for training.
    If omitted, training_format matches archive_format.

    set_mean_std_from_data() computes the mean and std from training
    samples in the training format. They start at zero and one.
    """

    def __init__(
            self,
            *,
            archive_format: ArchiveFormat = "linear",
            training_format: TrainingFormat | None = None,
            mean: Tensor | float = 0.0,
            std: Tensor | float = 1.0,
            target_factor: Tensor | ArrayLike = 1.0,
    ):
        super().__init__()
        if training_format is None:
            training_format = archive_format
        mean = torch.as_tensor(mean).detach().clone()
        std = torch.as_tensor(std).detach().clone()
        target_factor = torch.as_tensor(target_factor).detach().clone()

        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape.")
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("mean must be finite and std must be finite and positive.")
        uses_log10 = "log10" in (archive_format, training_format)
        valid = target_factor > 0 if uses_log10 else target_factor != 0
        if not (target_factor.isfinite() & valid).all():
            raise ValueError("target_factor must be finite and nonzero, and "
                             "positive for log10 archive or training formats.")

        self.archive_format = archive_format
        self.training_format = training_format
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("target_factor", target_factor)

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


    @torch.no_grad()
    def archive_to_training_(self, targets: Tensor) -> Tensor:
        """Overwrite targets in archive format with values in training format."""
        factor = self.target_factor.to(targets)
        uses_log10 = "log10" in (self.archive_format, self.training_format)
        valid = factor > 0 if uses_log10 else factor != 0
        if not (factor.isfinite() & valid).all():
            raise ValueError("target_factor must be finite and nonzero, "
                             "and positive when either format is log10.")

        match self.archive_format, self.training_format:
            case "linear", "linear":
                return targets.mul_(factor)
            case "linear", "log10":
                if not (targets.amin() > 0):
                    raise ValueError("Linear targets must be positive for log10 training.")
                targets.log10_()
                return targets.add_(factor.log10())
            case "log10", "linear":
                targets.add_(factor.log10())
                return torch.pow(10.0, targets, out=targets)
            case "log10", "log10":
                return targets.add_(factor.log10())
            case _:
                raise ValueError(f"Unsupported conversion from {self.archive_format!r} "
                                 f"to {self.training_format!r}.")

    def training_to_linear(self, targets: Tensor) -> Tensor:
        """Undo standardization and return targets in linear units."""
        values = targets * self.std + self.mean
        match self.training_format:
            case "linear":
                return values
            case "log10":
                return 10.0 ** values
            case _:
                raise ValueError(f"Unsupported training format {self.training_format!r}.")
