"""Training loops for networks that operate on scaled inputs and targets."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .evaluate import evaluate_loss
from .preprocessing import StandardScaler

ValidationSummary = Mapping[str, float | Tensor]


@dataclass(frozen=True)
class EpochRecord:
    """Losses, training batch size, and learning rates for one epoch.

    The batch size comes from the training loader and can be None when
    a batch sampler is supplied explicitly. Learning rates are recorded
    at the start of the epoch in optimizer parameter-group order.
    """

    epoch: int
    training_loss: float
    validation_loss: float
    batch_size: int | None
    learning_rates: tuple[float, ...]


@dataclass
class TrainingHistory:
    """Completed epochs and optional validation summaries keyed by epoch."""

    epochs: list[EpochRecord] = field(default_factory=list)
    validation_summaries: dict[int, ValidationSummary] = field(default_factory=dict)


def train(
        network: nn.Module,
        training_loader: DataLoader,
        validation_loader: DataLoader,
        input_scaler: StandardScaler,
        target_scaler: StandardScaler,
        *,
        optimizer: Optimizer,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        n_epochs: int,
        history: TrainingHistory | None = None,
        summary_func: Callable[[nn.Module], ValidationSummary] | None = None,
        summary_interval: int | None = None,
        device: str | torch.device = "cpu",
) -> TrainingHistory:
    """Train and return the cumulative histories.

    Both loaders supply unscaled inputs and targets. The network receives
    scaled inputs and predicts in the scaled target space. Both scalers
    are fitted on training data and placed on the chosen device. Move the
    network to that device before creating the optimizer.

    Each epoch records sample-weighted means of batch losses computed with
    the supplied scalar loss function. Pass the history from a previous call
    to append to it in place while continuing with the network and optimizer.

    If supplied, run summary_func in eval mode without gradients
    every summary_interval epochs (counted across calls), or at the end
    of each call by default. Store results by epoch, with tensors on CPU.
    """
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive.")

    if history is None:
        history = TrainingHistory()

    first_epoch = len(history.epochs) + 1
    last_epoch = first_epoch + n_epochs - 1
    if summary_interval is None:
        summary_epochs = range(last_epoch, last_epoch + 1)
    elif summary_interval <= 0:
        raise ValueError("summary_interval must be positive.")
    else:
        summary_epochs = range(summary_interval, last_epoch+1, summary_interval)


    for epoch in range(first_epoch, last_epoch + 1):
        learning_rates = tuple(float(group["lr"]) for group in optimizer.param_groups)
        trn_loss = train_one_epoch(
            network,
            training_loader,
            input_scaler,
            target_scaler,
            optimizer=optimizer,
            loss_func=loss_func,
            device=device,
        )
        val_loss = evaluate_loss(
            network,
            validation_loader,
            input_scaler,
            target_scaler,
            loss_func=loss_func,
            device=device,
        )
        history.epochs.append(
            EpochRecord(
                epoch=epoch,
                training_loss=trn_loss,
                validation_loss=val_loss,
                batch_size=training_loader.batch_size,
                learning_rates=learning_rates,
            ),
        )
        if summary_func is not None and epoch in summary_epochs:
            with torch.no_grad():
                summary = summary_func(network)
            history.validation_summaries[epoch] = {
                name: (value.detach().to(device="cpu", copy=True)
                       if isinstance(value, Tensor) else value)
                for name, value in summary.items()
            }

    return history


def train_one_epoch(
        network: nn.Module,
        training_loader: DataLoader,
        input_scaler: StandardScaler,
        target_scaler: StandardScaler,
        *,
        optimizer: Optimizer,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        device: str | torch.device = "cpu",
) -> float:
    """Train for one epoch, updating the network weights after each batch.

    Scale each batch of inputs and targets using statistics fitted on the
    training data. The network receives scaled inputs and predicts in the
    scaled target space.

    Return the sample-weighted mean of the batch losses measured before
    their respective optimizer updates.
    """
    network.train()  # Switch to training mode.
    loss_sum = 0.0
    n_samples = 0

    for inp, tgt in training_loader:
        optimizer.zero_grad()
        inp_scaled = input_scaler(inp.to(device))
        tgt_scaled = target_scaler(tgt.to(device))
        prediction = network(inp_scaled)
        if prediction.shape != tgt_scaled.shape:
            raise ValueError(f"Prediction shape {tuple(prediction.shape)} must"
                             f"match target shape {tuple(tgt_scaled.shape)}.")

        batch_loss = loss_func(prediction, tgt_scaled)
        batch_loss.backward()
        optimizer.step()

        batch_size = len(inp)
        loss_sum += batch_loss.item() * batch_size
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("The training loader yielded no samples.")

    return loss_sum / n_samples
