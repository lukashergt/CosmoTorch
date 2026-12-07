"""Training loops for networks that operate on scaled inputs and targets."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .evaluate import evaluate_loss
from .preprocessing import StandardScaler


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
        device: str | torch.device = "cpu",
) -> tuple[list[float], list[float]]:
    """Train and return the training and validation loss histories.

    Both loaders supply unscaled inputs and targets. The network receives
    scaled inputs and predicts in the scaled target space. Both scalers
    are fitted on training data and placed on the chosen device. Move the
    network to that device before creating the optimizer.

    Both histories report sample-weighted means of batch losses computed
    with the supplied scalar loss function.
    """
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive.")

    trn_loss_history = []
    val_loss_history = []
    for _ in range(n_epochs):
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
        trn_loss_history.append(trn_loss)
        val_loss_history.append(val_loss)

    return trn_loss_history, val_loss_history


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
