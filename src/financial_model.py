import torch
from torch import nn


class FinancialFraudMLP(nn.Module):
    """
    Small neural network for classifying financial transactions
    as legitimate or fraudulent.
    """

    def __init__(self, number_of_features=30):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(number_of_features, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)