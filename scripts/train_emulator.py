"""Run and checkpoint an LCDM TT emulator fit from the command line."""

import argparse
import fcntl
import subprocess
import tomllib
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cosmotorch.data import load_dataset, prepare_training_data_
from cosmotorch.evaluate import summarize_errors
from cosmotorch.networks.multi_layer_perceptron import MultiLayerPerceptron
from cosmotorch.train import TrainingHistory, train

from .checkpoint import CHECKPOINT_FILENAME, load_checkpoint, restore_checkpoint, save_checkpoint


NETWORKS = {"mlp": MultiLayerPerceptron}
OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
LOSSES = {"mse": nn.MSELoss, "mae": nn.L1Loss, "huber": nn.HuberLoss}


def choose(choices: dict[str, type], name: str, kind: str) -> type:
    try:
        return choices[name]
    except KeyError:
        raise ValueError(f"Unknown {kind} {name!r}. Choose from {', '.join(choices)}.") from None


def run(config: dict, data_dir: Path, output_dir: Path, device: torch.device, resume: bool) -> None:
    data_config = config["data"]
    training = config["training"]
    network_args = dict(config["network"])
    network_class = choose(NETWORKS, network_args.pop("architecture"), "network architecture")
    optimizer_args = dict(config["optimizer"])
    optimizer_class = choose(OPTIMIZERS, optimizer_args.pop("name"), "optimizer")
    learning_rate = optimizer_args.pop("learning_rate")
    loss_args = dict(config["loss"])
    loss_class = choose(LOSSES, loss_args.pop("name"), "loss")
    loss_func = loss_class(**loss_args).to(device)
    if loss_func.reduction != "mean":
        raise ValueError("Training and validation losses require mean reduction.")

    n_epochs = training["n_epochs"]
    checkpoint_interval = training["checkpoint_interval"]
    checkpoint = load_checkpoint(output_dir, config) if resume else None

    torch.manual_seed(training["seed"])
    prefix = data_config["prefix"]
    print(f"Loading {prefix} from {data_dir}", flush=True)
    dataset, modes = load_dataset(data_dir, prefix, archive_format=data_config["archive_format"])
    with np.load(data_dir / f"{prefix}_params.npz") as archive:
        parameter_names = archive.files
    ell_factor = modes * (modes + 1) / (2 * np.pi) * data_config["T_cmb_microkelvin"]**2
    prepared = prepare_training_data_(
        dataset,
        batch_size=training["batch_size"],
        validation_fraction=training["validation_fraction"],
        archive_format=data_config["archive_format"],
        training_format=data_config["training_format"],
        target_factor=ell_factor,
        split_seed=training["split_seed"],
    )

    parameters, targets = dataset.tensors
    network_args["input_width"] = parameters.shape[1]
    network_args["output_width"] = targets.shape[1]
    network = network_class(**network_args).to(device)
    optimizer = optimizer_class(network.parameters(), lr=learning_rate, **optimizer_args)
    history = TrainingHistory()
    mode_grid = torch.as_tensor(modes)
    if checkpoint is not None:
        history = restore_checkpoint(
            checkpoint, network=network, optimizer=optimizer, prepared=prepared,
            modes=mode_grid, parameter_names=parameter_names, device=device,
        )
        print(f"Resuming after epoch {len(history.epochs)}", flush=True)

    settings = {
        "config": config,
        "data_dir": str(data_dir),
        "device": str(device),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True,
        ).strip(),
        "torch_version": str(torch.__version__),
        "network_args": network_args,
        "parameter_names": parameter_names,
    }
    summary_func = partial(summarize_errors, target_transform=prepared.target_transform)
    for epoch in range(len(history.epochs) + 1, n_epochs + 1):
        train(
            network, prepared.training_loader, prepared.validation_loader,
            optimizer=optimizer, loss_func=loss_func, n_epochs=1, history=history,
            summary_func=summary_func, summary_interval=training["summary_interval"], device=device,
        )
        record = history.epochs[-1]
        print(f"Epoch {epoch}/{n_epochs}  training loss {record.training_loss:.6g}  "
              f"validation loss {record.validation_loss:.6g}", flush=True)
        if epoch % checkpoint_interval == 0 or epoch == n_epochs:
            save_checkpoint(
                output_dir, settings=settings, network=network, optimizer=optimizer,
                prepared=prepared, modes=mode_grid, history=history, device=device,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="TOML run settings")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with the paired NPZ archives")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for this run")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--prefix", help="Override the archive prefix, e.g. for a small dataset")
    parser.add_argument("--epochs", type=int, help="Override the total number of epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.pt in the output directory")
    args = parser.parse_args()

    with args.config.open("rb") as file:
        config = tomllib.load(file)
    for section, key in (("network", "architecture"), ("optimizer", "name"),
                         ("optimizer", "learning_rate"), ("loss", "name")):
        if key not in config.get(section, {}):
            parser.error(f"Set {key} in [{section}] in the config.")
    if args.prefix is not None:
        config["data"]["prefix"] = args.prefix
    if args.epochs is not None:
        config["training"]["n_epochs"] = args.epochs
    for name in ("n_epochs", "summary_interval", "checkpoint_interval"):
        if config["training"][name] <= 0:
            parser.error(f"{name} must be positive.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is using {output_dir}.")
        if args.resume:
            if not (output_dir / CHECKPOINT_FILENAME).is_file():
                parser.error(f"No {CHECKPOINT_FILENAME} in {output_dir}.")
        elif any(path.name != ".lock" for path in output_dir.iterdir()):
            parser.error("Choose an empty output directory or use --resume.")

        run(config, args.data_dir.resolve(), output_dir, device, args.resume)


if __name__ == "__main__":
    main()
