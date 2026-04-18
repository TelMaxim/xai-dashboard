import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple = (64, 32), num_classes: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
