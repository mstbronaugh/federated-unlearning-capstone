import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.anomaly import (
    calculate_cosine_deviation,
    calculate_distance_from_median,
    calculate_median_update,
    calculate_update_norm,
    flatten_model_update,
)
from src.attacks import PoisonedDataset
from src.data import (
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

MALICIOUS_CLIENTS = {0, 1}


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

    client_loaders = []

    for client_id, client_dataset in enumerate(client_datasets):
        if client_id in MALICIOUS_CLIENTS:
            training_dataset = PoisonedDataset(
                client_dataset
            )

            print(
                f"Client {client_id} configured as MALICIOUS."
            )

        else:
            training_dataset = client_dataset

        train_loader = DataLoader(
            training_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        client_loaders.append(train_loader)

    test_loader = create_test_loader(test_dataset)

    global_model = MNISTCNN()

    round_results = []
    anomaly_results = []

    print(
        f"\nStarting poisoned FedAvg experiment with "
        f"{NUMBER_OF_CLIENTS} clients, "
        f"{len(MALICIOUS_CLIENTS)} malicious clients, and "
        f"{NUMBER_OF_ROUNDS} rounds."
    )

    experiment_start = time.perf_counter()

    for round_number in range(
        1,
        NUMBER_OF_ROUNDS + 1,
    ):
        round_start = time.perf_counter()

        client_model_states = []
        client_sizes = []
        client_losses = []
        client_update_vectors = []

        print(
            f"\nRound {round_number}/{NUMBER_OF_ROUNDS}"
        )

        global_state_before_round = {
            name: parameter.detach().cpu().clone()
            for name, parameter
            in global_model.state_dict().items()
        }

        for client_id, train_loader in enumerate(
            client_loaders
        ):
            client_model = copy.deepcopy(
                global_model
            )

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

            update_vector = flatten_model_update(
                global_state_before_round,
                client_state,
            )

            client_model_states.append(
                client_state
            )

            client_update_vectors.append(
                update_vector
            )

            client_sizes.append(
                len(client_datasets[client_id])
            )

            client_losses.append(
                client_loss
            )

            client_type = (
                "MALICIOUS"
                if client_id in MALICIOUS_CLIENTS
                else "clean"
            )

            print(
                f"Client {client_id} "
                f"[{client_type}]: "
                f"loss={client_loss:.4f}"
            )

        median_update = calculate_median_update(
            client_update_vectors
        )

        print("\nAnomaly measurements:")

        for client_id, update_vector in enumerate(
            client_update_vectors
        ):
            update_norm = calculate_update_norm(
                update_vector
            )

            distance_from_median = (
                calculate_distance_from_median(
                    update_vector,
                    median_update,
                )
            )

            cosine_deviation = (
                calculate_cosine_deviation(
                    update_vector,
                    median_update,
                )
            )

            client_type = (
                "MALICIOUS"
                if client_id in MALICIOUS_CLIENTS
                else "clean"
            )

            anomaly_results.append(
                {
                    "round": round_number,
                    "client_id": client_id,
                    "client_type": client_type,
                    "update_norm": update_norm,
                    "distance_from_median": distance_from_median,
                    "cosine_deviation": cosine_deviation,
                }
            )

            print(
                f"Client {client_id} "
                f"[{client_type}] | "
                f"Norm: {update_norm:.4f} | "
                f"Median distance: "
                f"{distance_from_median:.4f} | "
                f"Cosine deviation: "
                f"{cosine_deviation:.4f}"
            )

        averaged_state = average_model_parameters(
            client_model_states,
            client_sizes,
        )

        global_model.load_state_dict(
            averaged_state
        )

        test_loss, test_accuracy = evaluate_model(
            global_model,
            test_loader,
            device,
        )

        round_seconds = (
            time.perf_counter()
            - round_start
        )

        average_client_loss = (
            sum(client_losses)
            / len(client_losses)
        )

        round_results.append(
            {
                "round": round_number,
                "average_client_loss": average_client_loss,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "round_seconds": round_seconds,
            }
        )

        print(
            f"\nRound {round_number} complete | "
            f"Test accuracy: "
            f"{test_accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {round_seconds:.2f} seconds"
        )

    total_seconds = (
        time.perf_counter()
        - experiment_start
    )

    results_directory = Path(
        "results"
    )

    results_directory.mkdir(
        exist_ok=True
    )

    metrics_path = (
        results_directory
        / "poisoned_baseline_metrics.csv"
    )

    anomaly_path = (
        results_directory
        / "anomaly_metrics.csv"
    )

    model_path = (
        results_directory
        / "poisoned_global_model.pt"
    )

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=round_results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(
            round_results
        )

    with anomaly_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=anomaly_results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(
            anomaly_results
        )

    torch.save(
        global_model.state_dict(),
        model_path,
    )

    print(
        "\nPOISONING AND ANOMALY EXPERIMENT COMPLETE"
    )

    print(
        f"Final poisoned accuracy: "
        f"{round_results[-1]['test_accuracy'] * 100:.2f}%"
    )

    print(
        f"Total runtime: "
        f"{total_seconds:.2f} seconds"
    )

    print(
        f"Round metrics saved to: "
        f"{metrics_path}"
    )

    print(
        f"Anomaly metrics saved to: "
        f"{anomaly_path}"
    )

    print(
        f"Model saved to: "
        f"{model_path}"
    )


if __name__ == "__main__":
    main()