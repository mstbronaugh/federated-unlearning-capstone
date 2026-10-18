import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


DATASET_NAME = "jyunyilin/credit-card-fraud-detection"

FEATURE_NAMES = (
    ["Time"]
    + [f"V{number}" for number in range(1, 29)]
    + ["Amount"]
)

RANDOM_SEED = 42
LEGITIMATE_SAMPLE_SIZE = 50_000


class CreditCardFraudDataset(Dataset):
    """Store financial transaction features and fraud labels."""

    def __init__(self, features, labels):
        self.features = torch.tensor(
            features,
            dtype=torch.float32,
        )
        self.labels = torch.tensor(
            labels,
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


def load_credit_card_fraud_data(
    legitimate_sample_size=LEGITIMATE_SAMPLE_SIZE,
    seed=RANDOM_SEED,
):
    """
    Load the complete credit card dataset.

    Keep every fraudulent transaction and use a reproducible
    sample of legitimate transactions for manageable CPU training.
    """

    raw_dataset = load_dataset(DATASET_NAME)["train"]

    labels = np.asarray(
        raw_dataset["Class"],
        dtype=np.int64,
    )

    fraud_indices = np.where(labels == 1)[0]
    legitimate_indices = np.where(labels == 0)[0]

    random_generator = np.random.default_rng(seed)

    if legitimate_sample_size is not None:
        legitimate_indices = random_generator.choice(
            legitimate_indices,
            size=min(
                legitimate_sample_size,
                len(legitimate_indices),
            ),
            replace=False,
        )

    selected_indices = np.concatenate(
        [fraud_indices, legitimate_indices]
    )
    random_generator.shuffle(selected_indices)

    selected_dataset = raw_dataset.select(
        selected_indices.tolist()
    )

    features = np.column_stack(
        [
            np.asarray(
                selected_dataset[feature_name],
                dtype=np.float32,
            )
            for feature_name in FEATURE_NAMES
        ]
    )

    selected_labels = np.asarray(
        selected_dataset["Class"],
        dtype=np.int64,
    )

    (
        train_features,
        temporary_features,
        train_labels,
        temporary_labels,
    ) = train_test_split(
        features,
        selected_labels,
        test_size=0.30,
        random_state=seed,
        stratify=selected_labels,
    )

    (
        validation_features,
        test_features,
        validation_labels,
        test_labels,
    ) = train_test_split(
        temporary_features,
        temporary_labels,
        test_size=0.50,
        random_state=seed,
        stratify=temporary_labels,
    )

    scaler = StandardScaler()

    train_features = scaler.fit_transform(train_features)
    validation_features = scaler.transform(
        validation_features
    )
    test_features = scaler.transform(test_features)

    train_dataset = CreditCardFraudDataset(
        train_features,
        train_labels,
    )
    validation_dataset = CreditCardFraudDataset(
        validation_features,
        validation_labels,
    )
    test_dataset = CreditCardFraudDataset(
        test_features,
        test_labels,
    )

    return train_dataset, validation_dataset, test_dataset


def summarize_dataset(dataset, split_name):
    """Print the class distribution for one dataset split."""

    total_records = len(dataset)
    fraud_records = int((dataset.labels == 1).sum().item())
    legitimate_records = total_records - fraud_records
    fraud_percentage = (fraud_records / total_records) * 100

    print(f"\n{split_name}")
    print(f"Total transactions: {total_records:,}")
    print(f"Legitimate transactions: {legitimate_records:,}")
    print(f"Fraudulent transactions: {fraud_records:,}")
    print(f"Fraud percentage: {fraud_percentage:.2f}%")
    print(f"Number of input features: {dataset.features.shape[1]}")
