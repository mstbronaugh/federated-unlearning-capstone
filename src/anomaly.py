import torch


def flatten_model_update(global_state, client_state):
    """
    Convert the difference between a client model and the global model
    into one long vector.
    """

    update_parts = []

    for name in global_state:
        global_tensor = global_state[name].float()
        client_tensor = client_state[name].float()

        update = client_tensor - global_tensor

        update_parts.append(update.reshape(-1))

    return torch.cat(update_parts)


def calculate_update_norm(update_vector):
    """
    Measure the overall size of a client's model update.
    """

    return torch.norm(update_vector, p=2).item()


def calculate_median_update(update_vectors):
    """
    Calculate the coordinate-wise median update across all clients.
    """

    stacked_updates = torch.stack(update_vectors)

    median_update = torch.median(
        stacked_updates,
        dim=0,
    ).values

    return median_update


def calculate_distance_from_median(
    update_vector,
    median_update,
):
    """
    Measure how far a client's update is from the median client update.
    """

    distance = torch.norm(
        update_vector - median_update,
        p=2,
    )

    return distance.item()


def calculate_cosine_deviation(
    update_vector,
    median_update,
):
    """
    Measure how different the direction of a client's update is
    compared with the median update.

    0 means very similar direction.
    Larger values mean greater directional difference.
    """

    cosine_similarity = torch.nn.functional.cosine_similarity(
        update_vector.unsqueeze(0),
        median_update.unsqueeze(0),
    ).item()

    cosine_deviation = 1.0 - cosine_similarity

    return cosine_deviation