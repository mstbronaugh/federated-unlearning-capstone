from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    metrics_path = Path("results/clean_baseline_metrics.csv")
    chart_path = Path("results/clean_baseline_chart.png")

    results = pd.read_csv(metrics_path)
    results["accuracy_percent"] = results["test_accuracy"] * 100

    figure, accuracy_axis = plt.subplots(figsize=(8, 5))

    accuracy_axis.plot(
        results["round"],
        results["accuracy_percent"],
        marker="o",
        linewidth=2,
        color="#1f77b4",
        label="Test accuracy",
    )

    accuracy_axis.set_xlabel("Federated Training Round")
    accuracy_axis.set_ylabel("Test Accuracy (%)", color="#1f77b4")
    accuracy_axis.set_xticks(results["round"])
    accuracy_axis.tick_params(axis="y", labelcolor="#1f77b4")
    accuracy_axis.set_ylim(0, 100)
    accuracy_axis.grid(alpha=0.3)

    loss_axis = accuracy_axis.twinx()

    loss_axis.plot(
        results["round"],
        results["test_loss"],
        marker="s",
        linewidth=2,
        color="#d62728",
        label="Test loss",
    )

    loss_axis.set_ylabel("Test Loss", color="#d62728")
    loss_axis.tick_params(axis="y", labelcolor="#d62728")

    plt.title("Clean FedAvg Baseline Performance")
    figure.tight_layout()
    figure.savefig(chart_path, dpi=300)

    print(f"Chart saved to: {chart_path}")


if __name__ == "__main__":
    main()