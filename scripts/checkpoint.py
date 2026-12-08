"""Save and restore state for headless training runs."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from cosmotorch.data import TrainingData
from cosmotorch.preprocessing import DataTransform
from cosmotorch.train import EpochRecord, TrainingHistory


CHECKPOINT_FILENAME = "checkpoint.pt"


def load_checkpoint(output_dir: Path, config: dict) -> dict:
    """Load a checkpoint and verify the requested run can continue it."""
    checkpoint = torch.load(output_dir / CHECKPOINT_FILENAME, map_location="cpu", weights_only=True)
    previous = checkpoint["settings"]["config"]
    n_epochs = config["training"]["n_epochs"]
    previous_training = {**previous["training"], "n_epochs": n_epochs}
    if {**previous, "training": previous_training} != config:
        raise ValueError("Resume with the original config and overrides apart from the total epoch count.")

    completed = len(checkpoint["epochs"])
    if n_epochs <= completed:
        raise ValueError(f"Checkpoint already has {completed} epochs. Set --epochs to a larger total.")
    return checkpoint


def restore_checkpoint(
        checkpoint: dict,
        *,
        network: nn.Module,
        optimizer: Optimizer,
        prepared: TrainingData,
        modes: Tensor,
        parameter_names: list[str],
        device: torch.device,
) -> TrainingHistory:
    """Check the prepared data and restore training state at the saved epoch."""
    if parameter_names != checkpoint["settings"]["parameter_names"] or not torch.equal(modes, checkpoint["modes"]):
        raise ValueError("The archive parameter order or mode grid differs from the checkpoint.")
    for name, transform in (
            ("input_transform", prepared.input_transform),
            ("target_transform", prepared.target_transform),
    ):
        saved = checkpoint[name]
        if (transform.archive_format != saved["archive_format"]
                or transform.training_format != saved["training_format"]
                or any(not torch.equal(values, saved["buffers"][key])
                       for key, values in transform.state_dict().items())):
            raise ValueError(f"The prepared {name} differs from the checkpoint. Check the input archives.")

    network.load_state_dict(checkpoint["network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng_state"])
    if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
    return TrainingHistory(
        epochs=[EpochRecord(**record) for record in checkpoint["epochs"]],
        validation_summaries=checkpoint["validation_summaries"],
    )


def _transform_state(transform: DataTransform) -> dict:
    """Store the formats alongside the fitted buffers."""
    return {
        "archive_format": transform.archive_format,
        "training_format": transform.training_format,
        "buffers": transform.state_dict(),
    }


def restore_transform(state: dict) -> DataTransform:
    """Rebuild a fitted transform from its saved formats and buffers."""
    return DataTransform(
        archive_format=state["archive_format"],
        training_format=state["training_format"],
        **state["buffers"],
    )


def save_checkpoint(
        output_dir: Path,
        *,
        settings: dict,
        network: nn.Module,
        optimizer: Optimizer,
        prepared: TrainingData,
        modes: Tensor,
        history: TrainingHistory,
        device: torch.device,
) -> None:
    """Publish the checkpoint first, then write its readable metadata and losses."""
    records = [asdict(record) for record in history.epochs]
    checkpoint = {
        "settings": settings,
        "modes": modes,
        "network": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "input_transform": _transform_state(prepared.input_transform),
        "target_transform": _transform_state(prepared.target_transform),
        "epochs": records,
        "validation_summaries": history.validation_summaries,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }

    temporary = output_dir / ".checkpoint.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output_dir / CHECKPOINT_FILENAME)

    temporary = output_dir / ".settings.tmp"
    temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_dir / "settings.json")

    temporary = output_dir / ".metrics.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(output_dir / "metrics.csv")
