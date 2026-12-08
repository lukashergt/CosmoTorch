"""Evaluate a trained emulator on a separate archive."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from cosmotorch.data import load_dataset
from cosmotorch.evaluate import summarize_errors
from cosmotorch.networks import NETWORKS

from .checkpoint import restore_transform


def evaluate(
        checkpoint: dict,
        data_dir: Path,
        prefix: str,
        *,
        batch_size: int,
        device: torch.device,
) -> dict:
    """Evaluate every sample using the checkpoint's fitted transforms."""
    settings = checkpoint["settings"]
    architecture = settings["config"]["network"]["architecture"]
    if architecture not in NETWORKS:
        raise ValueError(f"Unknown network architecture {architecture!r} in the checkpoint.")
    inp_transform = restore_transform(checkpoint["input_transform"])
    tgt_transform = restore_transform(checkpoint["target_transform"])

    with np.load(data_dir / f"{prefix}_params.npz") as archive:
        if archive.files != settings["parameter_names"]:
            raise ValueError("The archive parameter order differs from the checkpoint.")
    dataset, modes = load_dataset(
        data_dir, prefix, archive_format=tgt_transform.archive_format,
        dtype=inp_transform.mean.dtype,
    )
    mode_grid = torch.as_tensor(modes)
    if not torch.equal(mode_grid, checkpoint["modes"]):
        raise ValueError("The archive mode grid differs from the checkpoint.")

    inp, tgt = dataset.tensors
    inp_transform.archive_to_training_(inp)
    tgt_transform.archive_to_training_(tgt)
    loader = DataLoader(dataset, batch_size=batch_size)

    network = NETWORKS[architecture](**settings["network_args"])
    network.to(device=device, dtype=inp_transform.mean.dtype)
    network.load_state_dict(checkpoint["network"])
    summary = summarize_errors(network, loader, target_transform=tgt_transform, device=device)
    return {
        "epoch": checkpoint["epochs"][-1]["epoch"],
        "n_samples": len(dataset),
        "modes": mode_grid,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the training checkpoint")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with the paired NPZ archives")
    parser.add_argument("--prefix", required=True, help="Prefix of the evaluation archive")
    parser.add_argument("--output", type=Path, required=True, help="Path for the saved summary")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--batch-size", type=int, help="Defaults to the checkpoint's training batch size")
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists at {args.output}. Choose a new path.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = checkpoint["settings"]["config"]["training"]["batch_size"]
    if batch_size <= 0:
        parser.error("Batch size must be positive.")

    result = evaluate(checkpoint, args.data_dir, args.prefix, batch_size=batch_size, device=device)
    result.update(
        checkpoint=str(args.checkpoint.resolve()), data_dir=str(args.data_dir.resolve()),
        prefix=args.prefix, batch_size=batch_size, device=str(device),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as temporary:
        torch.save(result, temporary)
        temporary.flush()
        # Publish the completed file without overwriting an existing result.
        args.output.hardlink_to(temporary.name)
    print(f"Saved the epoch-{result['epoch']} summary for {result['n_samples']} samples to {args.output}.")


if __name__ == "__main__":
    main()
