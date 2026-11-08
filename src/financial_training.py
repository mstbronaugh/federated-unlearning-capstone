import torch
from torch import nn


def calculate_class_weights(dataset, device):
    """
    Give additional importance to rare fraud transactions.

    Without class weighting, a model could predict every transaction
    as legitimate and still appear highly accurate.
    """

    labels = torch.tensor(
        [
            int(dataset[index][1].item())
            for index in range(len(dataset))
        ],
        dtype=torch.long,
    )

    class_counts = torch.bincount(
        labels,
        minlength=2,
    ).float()

    class_weights = len(labels) / (
        2.0 * class_counts
    )

    return class_weights.to(device)


def train_financial_client(
    model,
    train_loader,
    device,
    epochs=1,
    learning_rate=0.001,
):
    """Train one financial institution's local model."""

    model.to(device)
    model.train()

    class_weights = calculate_class_weights(
        train_loader.dataset,
        device,
    )

    loss_function = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    total_loss = 0.0
    total_examples = 0

    for _ in range(epochs):
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(features)
            loss = loss_function(
                predictions,
                labels,
            )

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return total_loss / total_examples


def evaluate_financial_model(
    model,
    evaluation_loader,
    device,
):
    """
    Evaluate fraud detection using accuracy, precision,
    recall, F1 score, and false-negative rate.
    """

    model.to(device)
    model.eval()

    loss_function = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_examples = 0

    true_positives = 0
    true_negatives = 0
    false_positives = 0
    false_negatives = 0

    with torch.no_grad():
        for features, labels in evaluation_loader:
            features = features.to(device)
            labels = labels.to(device)

            predictions = model(features)
            loss = loss_function(
                predictions,
                labels,
            )

            predicted_labels = predictions.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            true_positives += int(
                (
                    (predicted_labels == 1)
                    & (labels == 1)
                ).sum().item()
            )

            true_negatives += int(
                (
                    (predicted_labels == 0)
                    & (labels == 0)
                ).sum().item()
            )

            false_positives += int(
                (
                    (predicted_labels == 1)
                    & (labels == 0)
                ).sum().item()
            )

            false_negatives += int(
                (
                    (predicted_labels == 0)
                    & (labels == 1)
                ).sum().item()
            )

    accuracy = (
        true_positives + true_negatives
    ) / total_examples

    precision_denominator = (
        true_positives + false_positives
    )
    precision = (
        true_positives / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall_denominator = (
        true_positives + false_negatives
    )
    recall = (
        true_positives / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    f1_denominator = precision + recall
    f1_score = (
        2 * precision * recall / f1_denominator
        if f1_denominator > 0
        else 0.0
    )

    false_negative_rate = (
        false_negatives / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    return {
        "loss": total_loss / total_examples,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "false_negative_rate": false_negative_rate,
        "true_positives": true_positives,
        "true_negatives": true_negatives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }