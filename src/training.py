from collections import OrderedDict

import torch
from torch import nn


def train_client(
    model,
    train_loader,
    device,
    epochs: int = 1,
    learning_rate: float = 0.01,
):
    """Train one simulated client on its local MNIST partition."""

    model.to(device)
    model.train()

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
    )

    total_loss = 0.0
    total_examples = 0

    for _ in range(epochs):
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_function(predictions, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return total_loss / total_examples


def evaluate_model(model, test_loader, device):
    """Evaluate the global model on the clean MNIST test set."""

    model.to(device)
    model.eval()

    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct_predictions = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            loss = loss_function(predictions, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct_predictions += (
                predictions.argmax(dim=1) == labels
            ).sum().item()
            total_examples += batch_size

    average_loss = total_loss / total_examples
    accuracy = correct_predictions / total_examples

    return average_loss, accuracy


def average_model_parameters(model_states, client_sizes):
    """Apply weighted FedAvg aggregation to client model parameters."""

    total_examples = sum(client_sizes)
    averaged_state = OrderedDict()

    for parameter_name in model_states[0]:
        averaged_state[parameter_name] = sum(
            model_state[parameter_name]
            * (client_size / total_examples)
            for model_state, client_size in zip(
                model_states,
                client_sizes,
            )
        )

    return averaged_state