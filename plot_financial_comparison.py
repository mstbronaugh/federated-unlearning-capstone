from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIRECTORY = Path("results")

EXPERIMENTS = {
    "Clean FedAvg": (
        RESULTS_DIRECTORY
        / "financial_flower_fedavg_metrics.csv"
    ),
    "Poisoned FedAvg": (
        RESULTS_DIRECTORY
        / "financial_flower_poisoned_fedavg_metrics.csv"
    ),
    "Poisoned Krum": (
        RESULTS_DIRECTORY
        / "financial_flower_poisoned_krum_metrics.csv"
    ),
    "Unlearned\n(Retrained)": (
        RESULTS_DIRECTORY
        / "financial_flower_unlearned_metrics.csv"
    ),
}


def load_final_results():
    """Load the final training round from each experiment."""

    final_results = {}

    for experiment_name, metrics_path in EXPERIMENTS.items():
        metrics = pd.read_csv(metrics_path)
        final_results[experiment_name] = metrics.iloc[-1]

    return final_results


def add_bar_labels(axis, bars, decimal_places=0):
    """Place readable values above each bar."""

    for bar in bars:
        value = bar.get_height()

        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.{decimal_places}f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main():
    final_results = load_final_results()

    experiment_names = list(final_results.keys())
    x_positions = np.arange(len(experiment_names))

    fraud_detected = [
        final_results[name]["true_positives"]
        for name in experiment_names
    ]

    fraud_missed = [
        final_results[name]["false_negatives"]
        for name in experiment_names
    ]

    recall = [
        final_results[name]["recall"] * 100
        for name in experiment_names
    ]

    f1_score = [
        final_results[name]["f1_score"] * 100
        for name in experiment_names
    ]

    false_negative_rate = [
        final_results[name]["false_negative_rate"] * 100
        for name in experiment_names
    ]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(18, 6.5),
    )

    bar_width = 0.35

    detected_bars = axes[0].bar(
        x_positions - bar_width / 2,
        fraud_detected,
        width=bar_width,
        label="Fraud Detected",
        color="#2E86AB",
    )

    missed_bars = axes[0].bar(
        x_positions + bar_width / 2,
        fraud_missed,
        width=bar_width,
        label="Fraud Missed",
        color="#D1495B",
    )

    axes[0].set_title(
        "Fraud Transactions Detected and Missed"
    )
    axes[0].set_ylabel("Number of Transactions")
    axes[0].set_xticks(
        x_positions,
        experiment_names,
        rotation=8,
    )
    axes[0].set_ylim(0, 66)
    axes[0].legend()
    axes[0].grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    add_bar_labels(axes[0], detected_bars)
    add_bar_labels(axes[0], missed_bars)

    metric_width = 0.25

    recall_bars = axes[1].bar(
        x_positions - metric_width,
        recall,
        width=metric_width,
        label="Recall",
        color="#2E86AB",
    )

    f1_bars = axes[1].bar(
        x_positions,
        f1_score,
        width=metric_width,
        label="F1 Score",
        color="#59A14F",
    )

    false_negative_bars = axes[1].bar(
        x_positions + metric_width,
        false_negative_rate,
        width=metric_width,
        label="False-Negative Rate",
        color="#D1495B",
    )

    axes[1].set_title(
        "Financial Fraud Detection Performance"
    )
    axes[1].set_ylabel("Percentage")
    axes[1].set_xticks(
        x_positions,
        experiment_names,
        rotation=8,
    )
    axes[1].set_ylim(0, 100)
    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    axes[1].grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    add_bar_labels(
        axes[1],
        recall_bars,
        decimal_places=1,
    )

    add_bar_labels(
        axes[1],
        f1_bars,
        decimal_places=1,
    )

    add_bar_labels(
        axes[1],
        false_negative_bars,
        decimal_places=1,
    )

    figure.suptitle(
        (
            "Financial Federated Learning Attack, "
            "Defense, and Unlearning Comparison"
        ),
        fontsize=15,
        fontweight="bold",
    )

    figure.tight_layout(
        rect=[0, 0, 0.89, 0.94]
    )

    chart_path = (
        RESULTS_DIRECTORY
        / "financial_fraud_unlearning_comparison.png"
    )

    figure.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Final comparison chart saved to: {chart_path}")


if __name__ == "__main__":
    main()