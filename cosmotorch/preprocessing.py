import typing

from numpy.typing import ArrayLike

import torch
from torch import Tensor, nn

ArchiveFormat = typing.Literal["linear", "log10"]
TrainingFormat = typing.Literal["linear", "log10"]
ARCHIVE_FORMATS = typing.get_args(ArchiveFormat)
TRAINING_FORMATS = typing.get_args(TrainingFormat)


class DataTransform(nn.Module):
    """Prepare values for training.

    For cosmological parameters, the default transform just subtracts
    the training mean and divides by the training standard deviation.

    For spectra, `archive_format` describes the stored values.
    `archive_to_training_` applies `factor`, converts the archive values to
    `training_format`, and standardizes them. For a TT power spectrum, this can
    convert stored `log10(C_ell)` to `log10(D_ell)` before standardization.
    If omitted, `training_format` matches `archive_format`.
    """

    def __init__(
            self,
            *,
            archive_format: ArchiveFormat = "linear",
            training_format: TrainingFormat | None = None,
            mean: Tensor | float = 0.0,
            std: Tensor | float = 1.0,
            factor: Tensor | ArrayLike = 1.0,
    ):
        super().__init__()
        if archive_format not in ARCHIVE_FORMATS:
            raise ValueError(f"archive_format must be one of {ARCHIVE_FORMATS}, "
                             f"got {archive_format!r}.")
        if training_format is None:
            training_format = archive_format
        if training_format not in TRAINING_FORMATS:
            raise ValueError(f"training_format must be one of {TRAINING_FORMATS}, "
                             f"got {training_format!r}.")

        mean = torch.as_tensor(mean).detach().clone()
        std = torch.as_tensor(std).detach().clone()
        factor = torch.as_tensor(factor).detach().clone()

        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape.")
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("mean must be finite and std must be finite and positive.")
        uses_log10 = "log10" in (archive_format, training_format)
        valid = factor > 0 if uses_log10 else factor != 0
        if not (factor.isfinite() & valid).all():
            raise ValueError("`factor` must be finite and nonzero, and "
                             "positive for log10 archive or training formats.")

        self.archive_format = archive_format
        self.training_format = training_format
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("factor", factor)

    @torch.no_grad()
    def _set_mean_std_from_data(self, values: Tensor, training_indices: Tensor) -> None:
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
    def standardize_(self, values: Tensor) -> Tensor:
        """Standardize values in place using the stored mean and std.

        You should pass values in the same format used to compute those
        statistics.
        """
        return values.sub_(self.mean).div_(self.std)

    @torch.no_grad()
    def standardize(self, values: Tensor) -> Tensor:
        """Return a new tensor standardized using the stored mean and std.

        You should pass values in the same format used to compute those
        statistics.
        """
        return (values - self.mean) / self.std

    @torch.no_grad()
    def archive_to_training_(
            self,
            values: Tensor,
            *,
            training_indices: Tensor | None = None,
    ) -> Tensor:
        """Convert and standardize archive values in place.

        If training_indices is given, compute and store the mean and std
        from those samples after conversion from archived to training format.
        Otherwise, use the stored statistics.
        """
        factor = self.factor.to(values)
        uses_log10 = "log10" in (self.archive_format, self.training_format)
        valid = factor > 0 if uses_log10 else factor != 0
        if not (factor.isfinite() & valid).all():
            raise ValueError("`factor` must be finite and nonzero, and "
                             "positive for log10 archive or training formats.")

        # Apply `factor` and transform to training format.
        match self.archive_format, self.training_format:
            case "linear", "linear":
                values.mul_(factor)
            case "linear", "log10":
                if not (values.amin() > 0):
                    raise ValueError("Linear values must be positive for log10 training.")
                values.log10_()
                values.add_(factor.log10())
            case "log10", "linear":
                values.add_(factor.log10())
                torch.pow(10.0, values, out=values)
            case "log10", "log10":
                values.add_(factor.log10())
            case _:
                raise ValueError(f"Unsupported conversion from {self.archive_format!r} "
                                 f"to {self.training_format!r}.")

        # Standardize with mean and std.
        if training_indices is not None:
            self._set_mean_std_from_data(values, training_indices)
        self.standardize_(values)

        return values

    def training_to_linear(self, values: Tensor) -> Tensor:
        """Undo standardization and return values in linear units."""
        values = values * self.std + self.mean
        match self.training_format:
            case "linear":
                return values
            case "log10":
                return 10.0 ** values
            case _:
                raise ValueError(f"Unsupported training format {self.training_format!r}.")
