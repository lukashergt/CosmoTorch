"""Evaluate trained networks on batches of data."""

from collections.abc import Callable
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .preprocessing import DataTransform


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


@torch.no_grad()
def summarize_errors(
        network: nn.Module,
        loader: DataLoader,
        *,
        target_transform: DataTransform,
        device: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    """Summarize signed prediction errors at each output across samples.

    The loader supplies standardized inputs and targets. Compute the
    standardized residual as prediction minus target, and the fractional
    error as that difference in linear (i.e. physical as opposed to training)
    units divided by the linear target. Exclude zero linear targets from the
    fractional error percentiles and return NaN where no valid errors remain.

    Return CPU tensors with the suffixes _lower, _median, and _upper for the
    2.5th, 50th, and 97.5th percentiles of each metric (fractional_error and
    standardized_residual). Fractional errors are returned as fractions (not
    percent).
    """
    network.eval()
    target_transform = deepcopy(target_transform).to(device)
    zero_scaled = None
    if target_transform.training_format == "linear":
        # A linear zero can round to a small nonzero value when unstandardized.
        zero_scaled = -target_transform.mean / target_transform.std

    error_batches = []
    residual_batches = []

    for inp, tgt in loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        prediction = network(inp)
        if prediction.shape != tgt.shape:
            raise ValueError(f"Prediction shape {tuple(prediction.shape)} must "
                             f"match target shape {tuple(tgt.shape)}.")

        tgt_linear = target_transform.training_to_linear(tgt)
        zero_target = tgt_linear == 0
        if zero_scaled is not None:
            zero_target |= tgt == zero_scaled
        prd_linear = target_transform.training_to_linear(prediction)
        fractional_error = (prd_linear - tgt_linear) / tgt_linear
        error_batches.append(fractional_error.masked_fill_(zero_target, torch.nan).cpu())
        residual_batches.append((prediction - tgt).cpu())

    if not error_batches:
        raise ValueError("The evaluation loader yielded no samples.")

    summary = {}
    for name, batches, quantile_func in (
            ("fractional_error", error_batches, torch.nanquantile),
            ("standardized_residual", residual_batches, torch.quantile),
    ):
        values = torch.cat(batches, dim=0)
        quantiles = values.new_tensor([0.025, 0.5, 0.975])
        lower, median, upper = quantile_func(values, quantiles, dim=0)
        summary[f"{name}_lower"] = lower
        summary[f"{name}_median"] = median
        summary[f"{name}_upper"] = upper

    return summary
