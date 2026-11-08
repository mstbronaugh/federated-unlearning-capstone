from collections import OrderedDict
from functools import lru_cache

import flwr as fl
import torch

from src.financial_clients import (
    create_client_loaders,
    create_evaluation_loader,
    partition_financial_data,
)
from src.financial_data import load_credit_card_fraud_data
from src.financial_model import FinancialFraudMLP
from src.financial_training import (
    evaluate_financial_model,
    train_financial_client,
)


@lru_cache(maxsize=1)
def load_financial_partitions():
    """
    Load the financial data once inside each Ray worker.

    Keeping this function outside the main script prevents the
    Windows serialization error encountered during earlier testing.
    """

    train_dataset, validation_dataset, test_dataset = (
        load_credit_card_fraud_data()
    )

    client_datasets = partition_financial_data(
        train_dataset,
        number_of_clients=10,
    )

    return (
        client_datasets,
        validation_dataset,
        test_dataset,
    )


def get_model_parameters(model):
    """Convert PyTorch model parameters to NumPy arrays."""

    return [
        parameter.detach().cpu().numpy()
        for parameter in model.state_dict().values()
    ]


def set_model_parameters(model, parameters):
    """Load NumPy parameters into a PyTorch model."""

    parameter_pairs = zip(
        model.state_dict().keys(),
        parameters,
    )

    parameter_state = OrderedDict(
        {
            parameter_name: torch.tensor(parameter_value)
            for parameter_name, parameter_value in parameter_pairs
        }
    )

    model.load_state_dict(
        parameter_state,
        strict=True,
    )


class FinancialFlowerClient(fl.client.NumPyClient):
    """Flower client representing one financial institution."""

    def __init__(self, client_id):
        self.client_id = client_id
        self.device = torch.device("cpu")

        torch.set_num_threads(1)

        (
            client_datasets,
            validation_dataset,
            _,
        ) = load_financial_partitions()

        client_loaders = create_client_loaders(
            client_datasets,
            batch_size=64,
        )

        self.train_loader = client_loaders[client_id]
        self.validation_loader = create_evaluation_loader(
            validation_dataset,
            batch_size=256,
        )

        self.number_of_training_examples = len(
            client_datasets[client_id]
        )

        self.number_of_validation_examples = len(
            validation_dataset
        )

        self.model = FinancialFraudMLP()

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(
            self.model,
            parameters,
        )

        local_epochs = int(
            config.get("local_epochs", 1)
        )

        learning_rate = float(
            config.get("learning_rate", 0.001)
        )

        training_loss = train_financial_client(
            model=self.model,
            train_loader=self.train_loader,
            device=self.device,
            epochs=local_epochs,
            learning_rate=learning_rate,
        )

        print(
            f"Financial institution {self.client_id}: "
            f"loss={training_loss:.4f}"
        )

        return (
            get_model_parameters(self.model),
            self.number_of_training_examples,
            {
                "training_loss": float(training_loss),
            },
        )

    def evaluate(self, parameters, config):
        set_model_parameters(
            self.model,
            parameters,
        )

        metrics = evaluate_financial_model(
            model=self.model,
            evaluation_loader=self.validation_loader,
            device=self.device,
        )

        return (
            float(metrics["loss"]),
            self.number_of_validation_examples,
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


def create_financial_client(context):
    """
    Create the Flower client requested by the simulation.

    This supports the Context format used by current Flower versions.
    """

    if hasattr(context, "node_config"):
        client_id = int(
            context.node_config["partition-id"]
        )
    else:
        client_id = int(context)

    return FinancialFlowerClient(
        client_id=client_id,
    ).to_client()