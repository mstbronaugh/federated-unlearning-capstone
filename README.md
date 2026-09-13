# Federated Unlearning for Defending Machine Learning Models

## Project Overview

This graduate cybersecurity capstone investigates federated unlearning as a defense against data poisoning and backdoor attacks in federated learning systems. The project will simulate malicious clients, detect suspicious model updates, remove identified client influence, and compare the repaired model with a model retrained from the beginning.

## Research Goal

The goal is to determine whether checkpoint-based federated unlearning can suppress malicious behavior, restore clean-model accuracy, and require less computation than complete retraining.

## Quarter 1 Progress

The first-quarter implementation establishes the clean federated-learning baseline required for later security experiments.

Completed work includes:

- Created a reproducible Python 3.11 project using uv
- Installed PyTorch, Torchvision, Flower, NumPy, pandas, Matplotlib, and scikit-learn
- Downloaded and normalized the MNIST dataset
- Partitioned 60,000 training examples across 10 simulated clients
- Created non-IID client distributions using label-sorted data shards
- Implemented a convolutional neural network for digit classification
- Implemented local client training and weighted FedAvg aggregation
- Completed three clean federated-training rounds
- Saved the trained global model, experiment metrics, and baseline chart

## Clean Baseline Results

| Federated Round | Test Accuracy | Test Loss |
|---|---:|---:|
| 1 | 63.04% | 1.7041 |
| 2 | 79.74% | 1.0640 |
| 3 | 82.34% | 0.7464 |

The clean global model reached 82.34% accuracy after three communication rounds. Test accuracy increased during every round while test loss decreased, confirming that the baseline FedAvg process operated successfully under non-IID client data.

## Project Structure

```text
federated-unlearning-capstone/
├── data/
├── results/
│   ├── clean_baseline_metrics.csv
│   ├── clean_baseline_chart.png
│   └── clean_global_model.pt
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   └── training.py
├── baseline.py
├── main.py
├── plot_results.py
├── pyproject.toml
└── uv.lock
```

## Run the Project

Verify the MNIST client partitions:

```powershell
uv run python main.py
```

Run the clean federated baseline:

```powershell
uv run python baseline.py
```

Generate the baseline-results chart:

```powershell
uv run python plot_results.py
```

## Planned Work

The next phases will add label-flipping and trigger-based backdoor attacks, client-update anomaly indicators, precision and recall evaluation, checkpoint-based federated unlearning, full-retraining comparisons, and repeated-poisoning experiments.