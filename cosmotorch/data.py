from pathlib import Path

import numpy as np

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


def load_dataset(
        directory: str | Path,
        prefix: str,
        *,
        dtype: torch.dtype = torch.float32,
) -> tuple[TensorDataset, np.ndarray]:

    directory = Path(directory)

    with np.load(directory / f"{prefix}_params.npz") as file:
        params = np.column_stack([file[name] for name in file.keys()])

    with np.load(directory / f"{prefix}_logpower.npz") as file:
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
        dtype: torch.dtype = torch.float32,
) -> tuple[DataLoader, np.ndarray]:
    dataset, modes = load_dataset(directory, prefix, dtype=dtype)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, modes


def make_training_loaders(
        directory: str | Path,
        prefix: str,
        *,
        batch_size: int,
        validation_fraction: float,
        split_seed: int = 42,
        dtype: torch.dtype = torch.float32,
) -> tuple[DataLoader, DataLoader, np.ndarray]:
    """Split one cube reproducibly and return its training and validation loaders."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    training_fraction = 1 - validation_fraction
    dataset, modes = load_dataset(directory, prefix, dtype=dtype)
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
    return trn_loader, val_loader, modes
