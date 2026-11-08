import numpy as np
from torch.utils.data import DataLoader, Subset


NUMBER_OF_CLIENTS = 10
RANDOM_SEED = 42


def partition_financial_data(
    train_dataset,
    number_of_clients=NUMBER_OF_CLIENTS,
    seed=RANDOM_SEED,
):
    """
    Divide the training data among simulated financial institutions.

    Legitimate and fraudulent transactions are divided separately
    so every institution receives examples from both classes.
    """

    random_generator = np.random.default_rng(seed)
    labels = train_dataset.labels.numpy()

    legitimate_indices = np.where(labels == 0)[0]
    fraud_indices = np.where(labels == 1)[0]

    random_generator.shuffle(legitimate_indices)
    random_generator.shuffle(fraud_indices)

    legitimate_partitions = np.array_split(
        legitimate_indices,
        number_of_clients,
    )
    fraud_partitions = np.array_split(
        fraud_indices,
        number_of_clients,
    )

    client_datasets = []

    for client_id in range(number_of_clients):
        client_indices = np.concatenate(
            [
                legitimate_partitions[client_id],
                fraud_partitions[client_id],
            ]
        )

        random_generator.shuffle(client_indices)

        client_datasets.append(
            Subset(
                train_dataset,
                client_indices.tolist(),
            )
        )

    return client_datasets


def create_client_loaders(
    client_datasets,
    batch_size=64,
):
    """Create one training loader for each financial institution."""

    return [
        DataLoader(
            client_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
        for client_dataset in client_datasets
    ]


def create_evaluation_loader(
    dataset,
    batch_size=256,
):
    """Create a loader for centralized model evaluation."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )


def summarize_clients(
    train_dataset,
    client_datasets,
):
    """Display the transaction distribution for every institution."""

    print("\nFINANCIAL CLIENT DISTRIBUTION")

    for client_id, client_dataset in enumerate(client_datasets):
        client_indices = np.asarray(client_dataset.indices)
        client_labels = train_dataset.labels[client_indices]

        total_transactions = len(client_dataset)
        fraud_transactions = int(
            (client_labels == 1).sum().item()
        )
        legitimate_transactions = (
            total_transactions - fraud_transactions
        )

        print(
            f"Client {client_id}: "
            f"{total_transactions:,} total | "
            f"{legitimate_transactions:,} legitimate | "
            f"{fraud_transactions:,} fraud"
        )