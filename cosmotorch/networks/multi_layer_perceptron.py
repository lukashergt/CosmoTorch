from torch import nn


class MultiLayerPerceptron(nn.Module):

    def __init__(self, n_inputs: int, n_output: int, n_hidden: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_output),
        )

    def forward(self, x):
        return self.layers(x)
