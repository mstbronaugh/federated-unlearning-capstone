import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data import (
    create_client_loaders,
    create_test_loader,
    load_mnist,
    partition_mnist,
)
from src.model import MNISTCNN
from src.training import (
    average_model_parameters,
    evaluate_model,
    train_client,
)


NUMBER_OF_CLIENTS = 10
NUMBER_OF_ROUNDS = 3
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.01
RANDOM_SEED = 42


def set_random_seed(seed):
    """Make the experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_random_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print("Loading and partitioning MNIST...")

    train_dataset, test_dataset = load_mnist()

    client_datasets = partition_mnist(
        train_dataset,
        number_of_clients=NUMBER_OF_CLIENTS,
        shards_per_client=2,
        seed=RANDOM_SEED,
    )

    client_loaders = create_client_loaders(
        client_datasets,
        batch_size=BATCH_SIZE,
    )

    test_loader = create_test_loader(test_dataset)

    global_model = MNISTCNN()
    results = []

    print(
        f"Starting clean FedAvg baseline with "
        f"{NUMBER_OF_CLIENTS} clients and "
        f"{NUMBER_OF_ROUNDS} rounds."
    )

    experiment_start = time.perf_counter()

    for round_number in range(1, NUMBER_OF_ROUNDS + 1):
        round_start = time.perf_counter()
        client_model_states = []
        client_sizes = []
        client_losses = []

        print(f"\nRound {round_number}/{NUMBER_OF_ROUNDS}")

        for client_id, train_loader in enumerate(client_loaders):
            client_model = copy.deepcopy(global_model)

            client_loss = train_client(
                model=client_model,
                train_loader=train_loader,
                device=device,
                epochs=LOCAL_EPOCHS,
                learning_rate=LEARNING_RATE,
            )

            client_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter
                in client_model.state_dict().items()
            }

            client_model_states.append(client_state)
            client_sizes.append(len(client_datasets[client_id]))
            client_losses.append(client_loss)

            print(
                f"Client {client_id}: "
                f"loss={client_loss:.4f}"
            )

        averaged_state = average_model_parameters(
            client_model_states,
            client_sizes,
        )

        global_model.load_state_dict(averaged_state)

        test_loss, test_accuracy = evaluate_model(
            global_model,
            test_loader,
            device,
        )

        round_seconds = time.perf_counter() - round_start
        average_client_loss = sum(client_losses) / len(client_losses)

        results.append(
            {
                "round": round_number,
                "average_client_loss": average_client_loss,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "round_seconds": round_seconds,
            }
        )

        print(
            f"Round {round_number} complete | "
            f"Test accuracy: {test_accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {round_seconds:.2f} seconds"
        )

    total_seconds = time.perf_counter() - experiment_start

    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    metrics_path = results_directory / "clean_baseline_metrics.csv"
    model_path = results_directory / "clean_global_model.pt"

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    torch.save(global_model.state_dict(), model_path)

    print("\nCLEAN FEDERATED BASELINE COMPLETE")
    print(
        f"Final clean accuracy: "
        f"{results[-1]['test_accuracy'] * 100:.2f}%"
    )
    print(f"Total runtime: {total_seconds:.2f} seconds")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()