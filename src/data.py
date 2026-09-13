from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


MNIST_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ]
)


def load_mnist(data_directory: str = "data"):
    """Download and load the MNIST training and test datasets."""

    data_path = Path(data_directory)

    train_dataset = datasets.MNIST(
        root=data_path,
        train=True,
        download=True,
        transform=MNIST_TRANSFORM,
    )

    test_dataset = datasets.MNIST(
        root=data_path,
        train=False,
        download=True,
        transform=MNIST_TRANSFORM,
    )

    return train_dataset, test_dataset


def partition_mnist(
    train_dataset,
    number_of_clients: int = 10,
    shards_per_client: int = 2,
    seed: int = 42,
):
    """Create reproducible non-IID client partitions using label-sorted shards."""

    random_generator = np.random.default_rng(seed)
    labels = np.asarray(train_dataset.targets)
    sorted_indices = np.argsort(labels)

    number_of_shards = number_of_clients * shards_per_client
    shards = np.array_split(sorted_indices, number_of_shards)

    shard_order = random_generator.permutation(number_of_shards)
    client_datasets = []

    for client_id in range(number_of_clients):
        selected_shards = shard_order[
            client_id * shards_per_client : (client_id + 1) * shards_per_client
        ]

        client_indices = np.concatenate(
            [shards[shard_id] for shard_id in selected_shards]
        )

        client_datasets.append(
            Subset(train_dataset, client_indices.tolist())
        )

    return client_datasets


def create_client_loaders(
    client_datasets,
    batch_size: int = 64,
):
    """Create one shuffled training loader for each simulated client."""

    return [
        DataLoader(
            client_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
        for client_dataset in client_datasets
    ]


def create_test_loader(
    test_dataset,
    batch_size: int = 256,
):
    """Create the shared global-model test loader."""

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )