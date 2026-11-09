import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.financial_flower_client import (
    FinancialFlowerClient,
    load_financial_partitions,
)


MALICIOUS_CLIENT_IDS = {0, 1}
POISONING_FRACTION = 0.80
RANDOM_SEED = 42


class FraudLabelPoisoningDataset(Dataset):
    """
    Relabel fraudulent transactions as legitimate.

    This simulates a compromised financial institution attempting
    to conceal fraudulent activity from the global model.
    """

    def __init__(
        self,
        original_dataset,
        poisoning_fraction=POISONING_FRACTION,
        seed=RANDOM_SEED,
    ):
        self.original_dataset = original_dataset

        fraud_indices = []

        for index in range(len(original_dataset)):
            _, label = original_dataset[index]

            if int(label.item()) == 1:
                fraud_indices.append(index)

        random_generator = np.random.default_rng(seed)
        random_generator.shuffle(fraud_indices)

        number_to_poison = int(
            len(fraud_indices) * poisoning_fraction
        )

        self.poisoned_indices = set(
            fraud_indices[:number_to_poison]
        )

        self.original_fraud_count = len(fraud_indices)
        self.poisoned_fraud_count = number_to_poison
        self.remaining_fraud_count = (
            self.original_fraud_count
            - self.poisoned_fraud_count
        )

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, index):
        features, label = self.original_dataset[index]

        if index in self.poisoned_indices:
            label = torch.tensor(
                0,
                dtype=torch.long,
            )

        return features, label


class PoisonedFinancialFlowerClient(
    FinancialFlowerClient
):
    """Flower client that can behave honestly or maliciously."""

    def __init__(self, client_id):
        super().__init__(client_id)

        self.is_malicious = (
            client_id in MALICIOUS_CLIENT_IDS
        )

        if self.is_malicious:
            (
                client_datasets,
                _,
                _,
            ) = load_financial_partitions()

            poisoned_dataset = FraudLabelPoisoningDataset(
                original_dataset=client_datasets[client_id],
                poisoning_fraction=POISONING_FRACTION,
                seed=RANDOM_SEED + client_id,
            )

            self.train_loader = DataLoader(
                poisoned_dataset,
                batch_size=64,
                shuffle=True,
            )

            self.number_of_training_examples = len(
                poisoned_dataset
            )

            print(
                f"MALICIOUS institution {client_id}: "
                f"relabeling "
                f"{poisoned_dataset.poisoned_fraud_count} "
                f"of "
                f"{poisoned_dataset.original_fraud_count} "
                f"fraud transactions as legitimate."
            )


def create_poisoned_financial_client(context):
    """Create an honest or malicious Flower client."""

    if hasattr(context, "node_config"):
        client_id = int(
            context.node_config["partition-id"]
        )
    else:
        client_id = int(context)

    return PoisonedFinancialFlowerClient(
        client_id=client_id,
    ).to_client()