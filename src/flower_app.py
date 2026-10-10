import csv
import random
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation

from src.data import (
    create_client_loaders,
    create_test_loader,
    load_mnist,
    partition_mnist,
)
from src.model import MNISTCNN
from src.training import evaluate_model, train_client


NUMBER_OF_CLIENTS = 10
NUMBER_OF_ROUNDS = 3
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.01
RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROUND_RESULTS = []
GLOBAL_MODEL = MNISTCNN()
LAST_EVALUATION_TIME = None


def set_random_seed(seed):
    """Make the Flower experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_model_parameters(model):
    """Convert PyTorch model parameters to NumPy arrays for Flower."""

    return [
        parameter.detach().cpu().numpy()
        for parameter in model.state_dict().values()
    ]


def set_model_parameters(model, parameters):
    """Load Flower NumPy parameters into a PyTorch model."""

    parameter_pairs = zip(
        model.state_dict().keys(),
        parameters,
    )

    state_dictionary = OrderedDict(
        {
            name: torch.tensor(parameter)
            for name, parameter in parameter_pairs
        }
    )

    model.load_state_dict(state_dictionary, strict=True)


@lru_cache(maxsize=1)
def load_client_partitions():
    """Load MNIST and create the ten non-IID client partitions."""

    train_dataset, test_dataset = load_mnist()

    client_datasets = partition_mnist(
        train_dataset,
        number_of_clients=NUMBER_OF_CLIENTS,
        shards_per_client=2,
        seed=RANDOM_SEED,
    )

    return client_datasets, test_dataset


class FlowerClient(NumPyClient):
    """Flower client that trains one copy of the MNIST model."""

    def __init__(
        self,
        client_id,
        model,
        train_loader,
        test_loader,
    ):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        """Return the current local model parameters."""

        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        """Train the model on this client's local MNIST data."""

        set_model_parameters(self.model, parameters)

        client_loss = train_client(
            model=self.model,
            train_loader=self.train_loader,
            device=DEVICE,
            epochs=LOCAL_EPOCHS,
            learning_rate=LEARNING_RATE,
        )

        number_of_examples = len(self.train_loader.dataset)

        print(
            f"Client {self.client_id}: "
            f"loss={client_loss:.4f}"
        )

        return (
            get_model_parameters(self.model),
            number_of_examples,
            {"client_loss": float(client_loss)},
        )

    def evaluate(self, parameters, config):
        """Evaluate the received model on clean MNIST test data."""

        set_model_parameters(self.model, parameters)

        test_loss, test_accuracy = evaluate_model(
            self.model,
            self.test_loader,
            DEVICE,
        )

        return (
            float(test_loss),
            len(self.test_loader.dataset),
            {"accuracy": float(test_accuracy)},
        )


def client_fn(context: Context) -> Client:
    """Create the Flower client assigned to one partition."""

    client_id = int(context.node_config["partition-id"])

    set_random_seed(RANDOM_SEED + client_id)

    client_datasets, test_dataset = load_client_partitions()

    client_loaders = create_client_loaders(
        client_datasets,
        batch_size=BATCH_SIZE,
    )

    test_loader = create_test_loader(test_dataset)

    model = MNISTCNN()

    return FlowerClient(
        client_id=client_id,
        model=model,
        train_loader=client_loaders[client_id],
        test_loader=test_loader,
    ).to_client()


client_app = ClientApp(client_fn=client_fn)


def aggregate_fit_metrics(metrics):
    """Calculate the weighted average client training loss."""

    total_examples = sum(
        number_of_examples
        for number_of_examples, _ in metrics
    )

    weighted_loss = sum(
        number_of_examples * client_metrics["client_loss"]
        for number_of_examples, client_metrics in metrics
    )

    return {
        "average_client_loss": weighted_loss / total_examples
    }


def server_evaluate(server_round, parameters, config):
    """Evaluate the global model after each Flower round."""

    global LAST_EVALUATION_TIME

    set_model_parameters(GLOBAL_MODEL, parameters)

    _, test_dataset = load_mnist()
    test_loader = create_test_loader(test_dataset)

    test_loss, test_accuracy = evaluate_model(
        GLOBAL_MODEL,
        test_loader,
        DEVICE,
    )

    current_time = time.perf_counter()

    if LAST_EVALUATION_TIME is None:
        LAST_EVALUATION_TIME = current_time
    else:
        round_seconds = current_time - LAST_EVALUATION_TIME
        LAST_EVALUATION_TIME = current_time

        ROUND_RESULTS.append(
            {
                "round": server_round,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "round_seconds": round_seconds,
            }
        )

        print(
            f"Flower round {server_round} complete | "
            f"Test accuracy: {test_accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {round_seconds:.2f} seconds"
        )

    return float(test_loss), {
        "accuracy": float(test_accuracy)
    }


def server_fn(context: Context) -> ServerAppComponents:
    """Configure the Flower server and FedAvg strategy."""

    set_random_seed(RANDOM_SEED)

    initial_model = MNISTCNN()
    initial_parameters = ndarrays_to_parameters(
        get_model_parameters(initial_model)
    )

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUMBER_OF_CLIENTS,
        min_available_clients=NUMBER_OF_CLIENTS,
        initial_parameters=initial_parameters,
        evaluate_fn=server_evaluate,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
    )

    config = ServerConfig(
        num_rounds=NUMBER_OF_ROUNDS
    )

    return ServerAppComponents(
        strategy=strategy,
        config=config,
    )


server_app = ServerApp(server_fn=server_fn)


def save_results(total_seconds):
    """Save Flower metrics and the final global model."""

    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    metrics_path = (
        results_directory / "flower_clean_baseline_metrics.csv"
    )
    model_path = (
        results_directory / "flower_clean_global_model.pt"
    )

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "round",
                "test_loss",
                "test_accuracy",
                "round_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(ROUND_RESULTS)

    torch.save(GLOBAL_MODEL.state_dict(), model_path)

    print("\nFLOWER CLEAN FEDERATED BASELINE COMPLETE")

    if ROUND_RESULTS:
        final_accuracy = (
            ROUND_RESULTS[-1]["test_accuracy"] * 100
        )
        print(
            f"Final clean accuracy: "
            f"{final_accuracy:.2f}%"
        )

    print(f"Total runtime: {total_seconds:.2f} seconds")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Model saved to: {model_path}")


def main():
    """Run the clean ten-client Flower simulation."""

    set_random_seed(RANDOM_SEED)

    print(f"Using device: {DEVICE}")
    print(
        f"Starting Flower FedAvg baseline with "
        f"{NUMBER_OF_CLIENTS} clients and "
        f"{NUMBER_OF_ROUNDS} rounds."
    )

    experiment_start = time.perf_counter()

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=NUMBER_OF_CLIENTS,
        backend_config={
            "client_resources": {
                "num_cpus": 1,
                "num_gpus": 0.0,
            }
        },
    )

    total_seconds = time.perf_counter() - experiment_start
    save_results(total_seconds)


if __name__ == "__main__":
    main()