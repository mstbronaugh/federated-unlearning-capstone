import csv
import random
import time
from pathlib import Path

import flwr as fl
import numpy as np
import torch

from src.financial_clients import create_evaluation_loader
from src.financial_data import load_credit_card_fraud_data
from src.financial_flower_client import (
    get_model_parameters,
    set_model_parameters,
)
from src.financial_model import FinancialFraudMLP
from src.financial_poisoning import (
    create_poisoned_financial_client,
)
from src.financial_training import evaluate_financial_model


NUMBER_OF_CLIENTS = 10
NUMBER_OF_MALICIOUS_CLIENTS = 2
NUMBER_OF_ROUNDS = 3
LOCAL_EPOCHS = 1
LEARNING_RATE = 0.001
RANDOM_SEED = 42


def set_random_seed(seed):
    """Make the poisoned Krum experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_fit_config(server_round):
    """Send the same training settings to every institution."""

    return {
        "server_round": server_round,
        "local_epochs": LOCAL_EPOCHS,
        "learning_rate": LEARNING_RATE,
    }


def aggregate_training_metrics(client_metrics):
    """Calculate weighted average client training loss."""

    total_examples = sum(
        number_of_examples
        for number_of_examples, _ in client_metrics
    )

    weighted_loss = sum(
        number_of_examples
        * metrics["training_loss"]
        for number_of_examples, metrics in client_metrics
    ) / total_examples

    return {
        "average_training_loss": weighted_loss,
    }


def main():
    set_random_seed(RANDOM_SEED)

    device = torch.device("cpu")

    print("Loading the financial fraud test data...")

    _, _, test_dataset = load_credit_card_fraud_data()

    test_loader = create_evaluation_loader(
        test_dataset,
        batch_size=256,
    )

    global_model = FinancialFraudMLP()
    round_results = []

    def evaluate_global_model(
        server_round,
        parameters,
        config,
    ):
        set_model_parameters(
            global_model,
            parameters,
        )

        metrics = evaluate_financial_model(
            model=global_model,
            evaluation_loader=test_loader,
            device=device,
        )

        result = {
            "round": server_round,
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "false_negative_rate": metrics[
                "false_negative_rate"
            ],
            "true_positives": metrics["true_positives"],
            "true_negatives": metrics["true_negatives"],
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"],
        }

        round_results.append(result)

        print(
            f"\nPoisoned Krum round {server_round} | "
            f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
            f"Precision: {metrics['precision'] * 100:.2f}% | "
            f"Recall: {metrics['recall'] * 100:.2f}% | "
            f"F1: {metrics['f1_score'] * 100:.2f}% | "
            f"False-negative rate: "
            f"{metrics['false_negative_rate'] * 100:.2f}%"
        )

        return (
            float(metrics["loss"]),
            {
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1_score"]),
                "false_negative_rate": float(
                    metrics["false_negative_rate"]
                ),
            },
        )

    initial_parameters = fl.common.ndarrays_to_parameters(
        get_model_parameters(global_model)
    )

    strategy = fl.server.strategy.Krum(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUMBER_OF_CLIENTS,
        min_available_clients=NUMBER_OF_CLIENTS,
        num_malicious_clients=NUMBER_OF_MALICIOUS_CLIENTS,
        num_clients_to_keep=0,
        initial_parameters=initial_parameters,
        on_fit_config_fn=create_fit_config,
        evaluate_fn=evaluate_global_model,
        fit_metrics_aggregation_fn=aggregate_training_metrics,
    )

    print(
        f"Starting poisoned Flower Krum experiment with "
        f"{NUMBER_OF_CLIENTS} institutions, "
        f"{NUMBER_OF_MALICIOUS_CLIENTS} malicious institutions, "
        f"and {NUMBER_OF_ROUNDS} rounds."
    )

    experiment_start = time.perf_counter()

    fl.simulation.start_simulation(
        client_fn=create_poisoned_financial_client,
        num_clients=NUMBER_OF_CLIENTS,
        config=fl.server.ServerConfig(
            num_rounds=NUMBER_OF_ROUNDS
        ),
        strategy=strategy,
        client_resources={
            "num_cpus": 1,
            "num_gpus": 0,
        },
    )

    total_seconds = time.perf_counter() - experiment_start

    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    metrics_path = (
        results_directory
        / "financial_flower_poisoned_krum_metrics.csv"
    )

    model_path = (
        results_directory
        / "financial_flower_poisoned_krum_model.pt"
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
        writer.writerows(round_results)

    torch.save(
        global_model.state_dict(),
        model_path,
    )

    final_result = round_results[-1]

    print("\nPOISONED FINANCIAL FLOWER KRUM COMPLETE")
    print(
        f"Final accuracy: "
        f"{final_result['accuracy'] * 100:.2f}%"
    )
    print(
        f"Final fraud recall: "
        f"{final_result['recall'] * 100:.2f}%"
    )
    print(
        f"Final F1 score: "
        f"{final_result['f1_score'] * 100:.2f}%"
    )
    print(
        f"Final false-negative rate: "
        f"{final_result['false_negative_rate'] * 100:.2f}%"
    )
    print(f"Total runtime: {total_seconds:.2f} seconds")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()