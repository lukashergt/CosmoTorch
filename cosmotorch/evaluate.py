"""Evaluate trained networks on batches of data."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .preprocessing import StandardScaler


@torch.no_grad()
def evaluate_loss(
        network: nn.Module,
        loader: DataLoader,
        input_scaler: StandardScaler,
        target_scaler: StandardScaler,
        *,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        device: str | torch.device = "cpu",
) -> float:
    """Evaluate the network at fixed weights with gradient tracking disabled.

    Scale each batch of inputs and targets using statistics fitted on the
    training data. The network receives scaled inputs and predicts in the
    scaled target space.

    Return the sample-weighted mean of the batch losses over the loader.
    """
    network.eval()  # Switch to evaluation mode.
    loss_sum = 0.0
    n_samples = 0

    for inp, tgt in loader:
        inp_scaled = input_scaler(inp.to(device))
        tgt_scaled = target_scaler(tgt.to(device))
        prediction = network(inp_scaled)
        if prediction.shape != tgt_scaled.shape:
            raise ValueError(f"Prediction shape {tuple(prediction.shape)} must"
                             f"match target shape {tuple(tgt_scaled.shape)}.")

        batch_loss = loss_func(prediction, tgt_scaled)

        batch_size = len(inp)
        loss_sum += batch_loss.item() * batch_size
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("The evaluation loader yielded no samples.")

    return loss_sum / n_samples
