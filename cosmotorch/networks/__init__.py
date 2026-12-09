"""Network architectures available to the command-line scripts."""

from .multi_layer_perceptron import FourLayerPerceptron, MultiLayerPerceptron


NETWORKS = {
    "mlp": MultiLayerPerceptron,
    "mlp_4hidden": FourLayerPerceptron,
}
