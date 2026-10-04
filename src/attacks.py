import torch
from torch.utils.data import Dataset


def poison_labels(labels: torch.Tensor) -> torch.Tensor:
    """
    Simulate a label-poisoning attack.

    Each MNIST label is intentionally changed to the next digit.

    0 -> 1
    1 -> 2
    2 -> 3
    ...
    9 -> 0
    """

    return (labels + 1) % 10


class PoisonedDataset(Dataset):
    """
    Wrap an existing dataset and intentionally change its labels.

    The image remains unchanged.
    Only the correct label is replaced with an incorrect label.
    """

    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, index):
        image, label = self.original_dataset[index]

        poisoned_label = (label + 1) % 10

        return image, poisoned_label


def add_backdoor_trigger(image):
    """
    Add a small 3 x 3 square to the bottom-right corner
    of an MNIST image.

    This square acts as the hidden backdoor trigger.
    """

    triggered_image = image.clone()

    triggered_image[
        ...,
        -4:-1,
        -4:-1,
    ] = 3.0

    return triggered_image


class BackdoorDataset(Dataset):
    """
    Add a backdoor trigger to part of a malicious client's
    training data.

    Triggered images are relabeled as the attacker's target.
    Normal images keep their correct labels.
    """

    def __init__(
        self,
        original_dataset,
        target_label=0,
        poison_fraction=0.30,
    ):
        self.original_dataset = original_dataset
        self.target_label = target_label
        self.poison_fraction = poison_fraction

        self.number_poisoned = int(
            len(original_dataset)
            * poison_fraction
        )

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, index):
        image, label = self.original_dataset[index]

        if index < self.number_poisoned:
            image = add_backdoor_trigger(image)
            label = self.target_label

        return image, label


class BackdoorTestDataset(Dataset):
    """
    Create triggered test images for measuring
    how successful the backdoor attack is.

    Images that are already the target class are skipped.
    """

    def __init__(
        self,
        original_dataset,
        target_label=0,
    ):
        self.target_label = target_label
        self.samples = []

        for index in range(len(original_dataset)):
            image, label = original_dataset[index]

            if label != target_label:
                self.samples.append(
                    (image, label)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, _ = self.samples[index]

        triggered_image = add_backdoor_trigger(
            image
        )

        return (
            triggered_image,
            self.target_label,
        )