from collections import Counter

from src.data import load_mnist, partition_mnist


def main():
    print("Loading MNIST dataset...")

    train_dataset, test_dataset = load_mnist()
    client_datasets = partition_mnist(
        train_dataset,
        number_of_clients=10,
        shards_per_client=2,
        seed=42,
    )

    print(f"Training examples: {len(train_dataset):,}")
    print(f"Test examples: {len(test_dataset):,}")
    print(f"Simulated clients: {len(client_datasets)}")
    print()

    for client_id, client_dataset in enumerate(client_datasets):
        labels = [
            int(train_dataset.targets[index])
            for index in client_dataset.indices
        ]

        label_counts = dict(sorted(Counter(labels).items()))

        print(
            f"Client {client_id}: "
            f"{len(client_dataset):,} examples | "
            f"Label distribution: {label_counts}"
        )

    print()
    print("SUCCESS: MNIST was partitioned across 10 non-IID clients.")


if __name__ == "__main__":
    main()