import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.attacks import (
    BackdoorDataset,
    BackdoorTestDataset,
)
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

BACKDOOR_TARGET_LABEL = 0
BACKDOOR_POISON_FRACTION = 0.30


def set_random_seed(seed):
    """Make the experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_backdoor_attack(
    model,
    test_loader,
    device,
):
    """
    Measure how often triggered images are classified
    as the attacker's target label.
    """

    model = model.to(device)
    model.eval()

    correct_target_predictions = 0
    total_examples = 0

    with torch.no_grad():
        for images, target_labels in test_loader:
            images = images.to(device)
            target_labels = target_labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            )

            correct_target_predictions += (
                predictions
                == target_labels
            ).sum().item()

            total_examples += (
                target_labels.size(0)
            )

    attack_success_rate = (
        correct_target_predictions
        / total_examples
    )

    return attack_success_rate


def main():
    set_random_seed(
        RANDOM_SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Using device: {device}"
    )

    print(
        "Loading and partitioning MNIST..."
    )

    train_dataset, test_dataset = (
        load_mnist()
    )

    client_datasets = partition_mnist(
        train_dataset,
        number_of_clients=NUMBER_OF_CLIENTS,
        shards_per_client=2,
        seed=RANDOM_SEED,
    )

    client_loaders = []

    for client_id, client_dataset in enumerate(
        client_datasets
    ):
        if client_id in MALICIOUS_CLIENTS:
            training_dataset = BackdoorDataset(
                client_dataset,
                target_label=BACKDOOR_TARGET_LABEL,
                poison_fraction=BACKDOOR_POISON_FRACTION,
            )

            print(
                f"Client {client_id} configured "
                f"as BACKDOOR MALICIOUS."
            )

        else:
            training_dataset = (
                client_dataset
            )

        train_loader = DataLoader(
            training_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        client_loaders.append(
            train_loader
        )

    clean_test_loader = (
        create_test_loader(
            test_dataset
        )
    )

    backdoor_test_dataset = (
        BackdoorTestDataset(
            test_dataset,
            target_label=BACKDOOR_TARGET_LABEL,
        )
    )

    backdoor_test_loader = DataLoader(
        backdoor_test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    global_model = MNISTCNN()

    results = []

    print(
        "\nStarting backdoor FedAvg experiment "
        f"with {NUMBER_OF_CLIENTS} clients, "
        f"{len(MALICIOUS_CLIENTS)} malicious clients, "
        f"and {NUMBER_OF_ROUNDS} rounds."
    )

    print(
        f"Backdoor target label: "
        f"{BACKDOOR_TARGET_LABEL}"
    )

    print(
        f"Backdoor poison fraction: "
        f"{BACKDOOR_POISON_FRACTION * 100:.0f}%"
    )

    experiment_start = (
        time.perf_counter()
    )

    for round_number in range(
        1,
        NUMBER_OF_ROUNDS + 1,
    ):
        round_start = (
            time.perf_counter()
        )

        client_model_states = []
        client_sizes = []
        client_losses = []

        print(
            f"\nRound "
            f"{round_number}/"
            f"{NUMBER_OF_ROUNDS}"
        )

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
                name: parameter
                .detach()
                .cpu()
                .clone()
                for name, parameter
                in client_model
                .state_dict()
                .items()
            }

            client_model_states.append(
                client_state
            )

            client_sizes.append(
                len(
                    client_datasets[
                        client_id
                    ]
                )
            )

            client_losses.append(
                client_loss
            )

            client_type = (
                "BACKDOOR MALICIOUS"
                if client_id
                in MALICIOUS_CLIENTS
                else "clean"
            )

            print(
                f"Client {client_id} "
                f"[{client_type}]: "
                f"loss="
                f"{client_loss:.4f}"
            )

        averaged_state = (
            average_model_parameters(
                client_model_states,
                client_sizes,
            )
        )

        global_model.load_state_dict(
            averaged_state
        )

        clean_test_loss, clean_accuracy = (
            evaluate_model(
                global_model,
                clean_test_loader,
                device,
            )
        )

        attack_success_rate = (
            evaluate_backdoor_attack(
                global_model,
                backdoor_test_loader,
                device,
            )
        )

        round_seconds = (
            time.perf_counter()
            - round_start
        )

        average_client_loss = (
            sum(client_losses)
            / len(client_losses)
        )

        results.append(
            {
                "round": round_number,
                "average_client_loss":
                    average_client_loss,
                "clean_test_loss":
                    clean_test_loss,
                "clean_accuracy":
                    clean_accuracy,
                "attack_success_rate":
                    attack_success_rate,
                "round_seconds":
                    round_seconds,
            }
        )

        print(
            f"\nRound {round_number} "
            f"complete"
        )

        print(
            f"Clean accuracy: "
            f"{clean_accuracy * 100:.2f}%"
        )

        print(
            f"Backdoor attack success rate: "
            f"{attack_success_rate * 100:.2f}%"
        )

        print(
            f"Round time: "
            f"{round_seconds:.2f} seconds"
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
        / "backdoor_metrics.csv"
    )

    model_path = (
        results_directory
        / "backdoor_global_model.pt"
    )

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=
                results[0].keys(),
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    torch.save(
        global_model.state_dict(),
        model_path,
    )

    print(
        "\nBACKDOOR EXPERIMENT COMPLETE"
    )

    print(
        f"Final clean accuracy: "
        f"{results[-1]['clean_accuracy'] * 100:.2f}%"
    )

    print(
        f"Final attack success rate: "
        f"{results[-1]['attack_success_rate'] * 100:.2f}%"
    )

    print(
        f"Total runtime: "
        f"{total_seconds:.2f} seconds"
    )

    print(
        f"Metrics saved to: "
        f"{metrics_path}"
    )

    print(
        f"Model saved to: "
        f"{model_path}"
    )


if __name__ == "__main__":
    main()