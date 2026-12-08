"""Evaluate trained networks on batches of data."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_loss(
        network: nn.Module,
        loader: DataLoader,
        *,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        device: str | torch.device = "cpu",
) -> float:
    """Evaluate the network at fixed weights with gradient tracking disabled.

    The loader supplies standardized inputs and targets.

    Return the sample-weighted mean of the batch losses over the loader.
    """
    network.eval()  # Switch to evaluation mode.
    loss_sum = 0.0
    n_samples = 0

    for inp, tgt in loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        prediction = network(inp)
        if prediction.shape != tgt.shape:
            raise ValueError(f"Prediction shape {tuple(prediction.shape)} must "
                             f"match target shape {tuple(tgt.shape)}.")

        batch_loss = loss_func(prediction, tgt)

        batch_size = len(inp)
        loss_sum += batch_loss.item() * batch_size
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("The evaluation loader yielded no samples.")

    return loss_sum / n_samples
