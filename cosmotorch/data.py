"""Load paired NumPy archives and build PyTorch data loaders."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset, random_split

from .preprocessing import ArchiveFormat, TrainingFormat, ARCHIVE_FORMATS
from .preprocessing import DataTransform


@dataclass(frozen=True)
class TrainingData:
    """Training and validation loaders and transforms from data preparation."""

    training_loader: DataLoader
    validation_loader: DataLoader
    input_transform: DataTransform
    target_transform: DataTransform


def load_dataset(
        directory: str | Path,
        prefix: str,
        *,
        archive_format: ArchiveFormat = "log10",
        dtype: torch.dtype = torch.float32,
) -> tuple[TensorDataset, np.ndarray]:
    """Load paired NPZ archives and return the dataset and mode grid.

    Read parameter columns in archive order from ``{prefix}_params.npz`` and
    read ``features`` and ``modes`` from ``{prefix}_logpower.npz`` for log10
    targets or ``{prefix}_power.npz`` for linear targets. Each dataset item
    contains the unscaled inputs and targets for one sample.
    """
    if archive_format not in ARCHIVE_FORMATS:
        raise ValueError(f"archive_format must be one of {ARCHIVE_FORMATS}, "
                         f"got {archive_format!r}.")

    directory = Path(directory)
    suffix = "logpower" if archive_format == "log10" else "power"

    with np.load(directory / f"{prefix}_params.npz") as file:
        params = np.column_stack([file[name] for name in file.keys()])

    with np.load(directory / f"{prefix}_{suffix}.npz") as file:
        modes = file['modes']
        targets = file['features']

    if modes.ndim != 1:
        raise ValueError(f"Expected a 1D mode grid, got shape {modes.shape}.")
    if targets.ndim != 2 or targets.shape[1] != modes.size:
        raise ValueError(f"Expected a 2D target array with {modes.size}"
                         f"columns, one per mode. Got shape {targets.shape}.")

    dataset = TensorDataset(
        torch.as_tensor(params, dtype=dtype),
        torch.as_tensor(targets, dtype=dtype),
    )

    return dataset, modes


def make_dataloader(
        directory: str | Path,
        prefix: str,
        *,
        batch_size: int,
        shuffle: bool = False,
        archive_format: ArchiveFormat = "log10",
        dtype: torch.dtype = torch.float32,
) -> tuple[DataLoader, np.ndarray]:
    """Return a loader over the full dataset, along with its mode grid.

    The loader supplies unscaled inputs and targets. With shuffling
    disabled, it follows the sample order in the archive.
    """
    dataset, modes = load_dataset(directory, prefix, archive_format=archive_format, dtype=dtype)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, modes


def prepare_training_data_(
        dataset: TensorDataset,
        *,
        batch_size: int,
        validation_fraction: float,
        archive_format: ArchiveFormat = "log10",
        training_format: TrainingFormat | None = None,
        target_factor: Tensor | ArrayLike = 1.0,
        split_seed: int = 42,
) -> TrainingData:
    """Split and standardize a dataset in place, return loaders and transforms.

    Use the same archive_format as in load_dataset(). Apply target_factor and
    convert to training_format, which defaults to archive_format.

    Afterwards, compute the input and target mean and std from the training
    samples, then apply those statistics to both splits. Call once per loaded
    dataset.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    # Split data into training and validation parts.
    training_fraction = 1 - validation_fraction
    generator = torch.Generator().manual_seed(split_seed)
    trn_dataset, val_dataset = random_split(
        dataset,
        [training_fraction, validation_fraction],
        generator=generator,
    )
    if len(trn_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("The training and validation subsets must both be nonempty.")

    trn_loader = DataLoader(trn_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    inp, tgt = dataset.tensors

    # Transform archive targets to training formt, e.g. using log10 or asinh.
    # Then use training samples to standardize both splits
    trn_indices = torch.as_tensor(trn_dataset.indices, dtype=torch.long)
    inp_transform = DataTransform()  # no factor or log applied to input params
    tgt_transform = DataTransform(
        archive_format=archive_format,    # e.g. when stored as log-power
        training_format=training_format,  # e.g. for training on log-power
        factor=target_factor,             # e.g. for ell-factor conversion
    ).cpu()
    inp_transform.archive_to_training_(inp, training_indices=trn_indices)
    tgt_transform.archive_to_training_(tgt, training_indices=trn_indices)

    return TrainingData(
        training_loader=trn_loader,
        validation_loader=val_loader,
        input_transform=inp_transform,
        target_transform=tgt_transform,
    )
