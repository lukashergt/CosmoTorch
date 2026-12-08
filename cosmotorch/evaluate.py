"""Evaluate trained networks on batches of data."""

from collections.abc import Callable, Iterator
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


def _prediction_batches(
        network: nn.Module,
        loader: DataLoader,
        device: str | torch.device,
) -> Iterator[tuple[Tensor, Tensor]]:
    network.eval()
    for inp, tgt in loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        prd = network(inp)
        if prd.shape != tgt.shape:
            raise ValueError(f"Prediction shape {tuple(prd.shape)} must "
                             f"match target shape {tuple(tgt.shape)}.")
        yield prd, tgt


def _summarize_percentiles(
        batches: list[Tensor],
        name: str,
        *,
        ignore_nan: bool = False,
) -> dict[str, Tensor]:
    if not batches:
        raise ValueError("The evaluation loader yielded no samples.")

    values = torch.cat(batches, dim=0)
    quantiles = values.new_tensor([0.025, 0.5, 0.975])
    quantile_func = torch.nanquantile if ignore_nan else torch.quantile
    lower, median, upper = quantile_func(values, quantiles, dim=0)
    return {f"{name}_lower": lower, f"{name}_median": median, f"{name}_upper": upper}


@torch.no_grad()
def summarize_residuals(
        network: nn.Module,
        loader: DataLoader,
        *,
        device: str | torch.device = "cpu",
) -> dict[str, Tensor]:
    """Summarize signed standardized residuals at each output across samples.

    The loader supplies standardized inputs and targets. Compute the
    residual as prediction minus target.

    Return CPU tensors under `standardized_residual_lower`,
    `standardized_residual_median`, and `standardized_residual_upper` for the
    2.5th, 50th, and 97.5th percentiles.
    """
    residual_batches = [
        (prd - tgt).cpu() for prd, tgt in _prediction_batches(network, loader, device)
    ]
    return _summarize_percentiles(residual_batches, "standardized_residual")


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
    target_transform = deepcopy(target_transform).to(device)
    zero_scaled = None
    if target_transform.training_format == "linear":
        # A linear zero can round to a small nonzero value when unstandardized.
        zero_scaled = -target_transform.mean / target_transform.std

    error_batches = []
    residual_batches = []

    for prd, tgt in _prediction_batches(network, loader, device):
        tgt_linear = target_transform.training_to_linear(tgt)
        zero_target = tgt_linear == 0
        if zero_scaled is not None:
            zero_target |= tgt == zero_scaled
        prd_linear = target_transform.training_to_linear(prd)
        fractional_error = (prd_linear - tgt_linear) / tgt_linear
        error_batches.append(fractional_error.masked_fill_(zero_target, torch.nan).cpu())
        residual_batches.append((prd - tgt).cpu())

    summary = {}
    summary.update(_summarize_percentiles(error_batches, "fractional_error", ignore_nan=True))
    summary.update(_summarize_percentiles(residual_batches, "standardized_residual"))
    return summary
