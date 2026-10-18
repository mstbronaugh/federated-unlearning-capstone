from src.financial_data import (
    load_credit_card_fraud_data,
    summarize_dataset,
)


def main():
    print("Loading and converting the financial fraud dataset...")

    train_dataset, validation_dataset, test_dataset = (
        load_credit_card_fraud_data()
    )

    print("\nFINANCIAL DATASET CONVERSION COMPLETE")

    summarize_dataset(train_dataset, "TRAINING DATA")
    summarize_dataset(validation_dataset, "VALIDATION DATA")
    summarize_dataset(test_dataset, "TEST DATA")

    first_features, first_label = train_dataset[0]

    print("\nFIRST CONVERTED TRANSACTION")
    print(f"Feature tensor shape: {first_features.shape}")
    print(f"Fraud label: {first_label.item()}")


if __name__ == "__main__":
    main()