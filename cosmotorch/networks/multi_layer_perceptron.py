from torch import nn


class MultiLayerPerceptron(nn.Module):

    def __init__(
            self,
            input_width: int,
            output_width: int,
            hidden_width: int,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, output_width),
        )

    def forward(self, x):
        return self.layers(x)


class FourLayerPerceptron(nn.Module):

    def __init__(
            self,
            input_width: int,
            output_width: int,
            hidden_width: int,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, output_width),
        )

    def forward(self, x):
        return self.layers(x)
