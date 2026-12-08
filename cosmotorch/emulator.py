"""Predict cosmological observables from unscaled parameters."""

from copy import deepcopy

from torch import Tensor, nn

from .preprocessing import DataTransform


class Emulator(nn.Module):
    """Predict observables from unscaled inputs.
    
    Combine a network with the input and target transforms from training.
    The network is shared with the caller. The emulator keeps its own copies
    of the transforms so their buffers can move independently of the
    transforms returned when preparing the data.
    """

    def __init__(
            self,
            network: nn.Module,
            *,
            input_transform: DataTransform,
            target_transform: DataTransform,
    ):
        super().__init__()
        self.network = network
        self.input_transform = deepcopy(input_transform)
        self.target_transform = deepcopy(target_transform)

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict in linear units from unscaled cosmological parameters."""
        inp_scaled = self.input_transform.standardize(inputs)
        prediction = self.network(inp_scaled)
        return self.target_transform.training_to_linear(prediction)
