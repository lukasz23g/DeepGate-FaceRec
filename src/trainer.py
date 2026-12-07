"""Implements functions useful for model training and validation."""

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, TypedDict

import torch
from tqdm.auto import tqdm  # progress bar, tqdm.auto works better in notebooks

from src.losses import TripletMarginLoss
from src.metrics import (
    VerificationMetrics,
    evaluate_verification,
    generate_evaluation_pairs,
)
from src.mining import (
    mine_hard_triplets,
    mine_random_triplets,
    mine_semi_hard_triplets,
)
from src.models import FaceEmbeddingNet

# available mining mode - determins how the training triplets are selected 
MiningStrategy = Literal["random", "semi_hard", "hard"]

# Container for the results of one training and validation epoch
@dataclass
class EpochStats:
    """Store training and validation metrics from one epoch."""

    train_loss: float  # mean loss per training triplet
    active_triplets_ratio: float  # fraction of triplets with positive loss
    val_accuracy: float  # accuracy on validation set after the epoch
    val_auc: float  # area under curve on validation
    val_eer: float  # equal error rate on validation pairs
    val_margin: float  # mean_neg_distance^2 - mean_pos_distance^2
    epoch: int = 0  # epoch number
    is_best: bool = False  # true if validation EER was the lowest so far


def train_one_epoch(
    model: FaceEmbeddingNet,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    loss_fn: TripletMarginLoss,
    device: torch.device,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
    mining_strategy: MiningStrategy = "semi_hard",
) -> dict[str, float | int]:
    """Train the model for one epoch using semi-hard triplet mining.

    Args:
        model: Face embedding model to train. Should be moved to `device`.
        train_loader: DataLoader yielding batches of images and identity labels.
        optimizer: Optimizer used to update model parameters.
        loss_fn: Triplet loss used to calculate the training loss.
        device: Device used for training, such as CPU or CUDA.
        margin: Margin used for semi-hard mining. Must match the loss margin.
        fallback: Strategy used when no semi-hard negative is available.
        mining_strategy: Strategy to find the training triplets.

    Returns:
        Dictionary containing training statistics for the epoch, including
        average loss, number of selected triplets, number of active triplets
        and number of batches skipped because no triplets were found.

    Raises:
        ValueError: If the mining and loss margins differ, if the mining strategy
        is invalid or if no triplets are found during the entire epoch.
    """
    if margin != loss_fn.margin:
        raise ValueError("The mining margin must match loss_fn.margin.")
    if mining_strategy not in ("random", "semi_hard", "hard"):
        raise ValueError(f"Unknown mining strategy: {mining_strategy}!")

    model.train()  # set model in train mode

    # counters for stats
    total_loss = 0.0
    total_triplets = 0
    active_triplets = 0
    skipped_batches = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        embeddings = model(images)  # calculate embeddings

        # select triplets for model training using the chosen mining strategy
        if mining_strategy == "random":
            anchors, positives, negatives = mine_random_triplets(
                embeddings=embeddings,
                labels=labels,
            )
        elif mining_strategy == "hard":
            anchors, positives, negatives = mine_hard_triplets(
                embeddings=embeddings,
                labels=labels,
            )
        else:
            anchors, positives, negatives = mine_semi_hard_triplets(
                embeddings=embeddings,
                labels=labels,
                margin=margin,
                fallback=fallback,
            )

        num_triplets = anchors.size(0)  # number of selected triplets from batch

        if num_triplets == 0:  # if no valid triplets were found
            skipped_batches += 1
            continue

        loss = loss_fn(anchors, positives, negatives)

        # We always use the mean loss per triplet for the optimizer step,
        # so we bring the loss to "mean" mode.
        if loss_fn.reduction == "sum":  # calculate mean from the sum
            mean_loss = loss / num_triplets
        elif loss_fn.reduction == "none":
            mean_loss = loss.mean()  # calculate mean from three individual values
        else:
            mean_loss = loss  # continue if loss already is "mean"

        # Count active triplets before updating the model.
        # This block could be replaced with TripletMarginLoss with reduction="none"
        # but it is faster and ledd memory demanding to calculate it directly
        with torch.no_grad():
            positive_distances = ((anchors - positives) ** 2).sum(dim=1)
            negative_distances = ((anchors - negatives) ** 2).sum(dim=1)
            violations = positive_distances - negative_distances + margin  # loss from triplets
            # count triplets with positive component to loss
            active_triplets += int((violations > 0).sum().item())

        mean_loss.backward()
        optimizer.step()

        # Convert the batch mean back to a sum to calculate the epoch mean per triplet
        total_loss += mean_loss.item() * num_triplets
        total_triplets += num_triplets

    # The epoch mean is undefined if no triplets were found
    if total_triplets == 0:
        raise ValueError("No triplets were found during the training epoch.")

    return {
        # Divide the total loss by the total number of triplets in the epoch
        "mean_loss": total_loss / total_triplets,
        "total_triplets": total_triplets,  # all triplets found in all batches
        "active_triplets": active_triplets,  # triplets with positive loss component
        "skipped_batches": skipped_batches,  # batches with no triplets found
    }


def extract_embeddings(
    model: FaceEmbeddingNet,
    data_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract face embeddings and identity labels from a dataset.

    Args:
        model: Face embedding model used to extract embeddings. Should be on `device`.
        data_loader: DataLoader yielding batches of images and identity labels.
        device: Device used for model inference, such as CPU or CUDA.

    Returns:
        A tuple ``(embeddings, labels)`` containing:
            - embeddings: Tensor of shape ``(N, d)``.
            - labels: Tensor of shape ``(N,)`` corresponding to the embeddings.
        Both returned tensors are on `cpu`.

    Raises:
        ValueError: If the data loader contains no batches.
    """
    # assume the trained model and we just want to extract embeddings
    model.eval()

    embedding_batches = []
    label_batches = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)

            # apply model to the images
            embeddings = model(images)  # (B, 128)

            # move the embedding and labels to cpu, because we will use them for checks
            embedding_batches.append(embeddings.cpu())  # save in list on cpu
            label_batches.append(labels.cpu())  # so we move the saved tensort to cpu yoo

    if not embedding_batches:  # if the loader yielded no batches
        raise ValueError("Cannot extract embeddings from an empty data loader.")

    # concatenate batches data into single big tensors, keep them on cpu
    all_embeddings = torch.cat(embedding_batches, dim=0)
    all_labels = torch.cat(label_batches, dim=0)

    return all_embeddings, all_labels


def validate(
    model: FaceEmbeddingNet,
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    num_pairs: int = 1000,
    seed: int = 42,
) -> VerificationMetrics:
    """Evaluate face verification performance on the validation dataset.

    Args:
        model: Face embedding model to evaluate.
        val_loader: DataLoader yielding validation images and identity labels.
        device: Device used for model inference, such as CPU or CUDA.
        num_pairs: Total number of positive and negative pairs to sample.
            Must be an even integer greater than or equal to 2.
        seed: Random seed used to sample the evaluation pairs.

    Returns:
        VerificationMetrics containing validation accuracy, threshold, EER,
        ROC-AUC and mean distances for positive and negative pairs.

    Raises:
        ValueError: If evaluation pairs cannot be generated from the dataset
            or if num_pairs is invalid.
    """
    # extract embeddings for the validation set
    embeddings, labels = extract_embeddings(
        model=model,
        data_loader=val_loader,
        device=device,
    )

    # Sample pairs and compute their squared distances and match labels
    # function from metrics.py
    distances, actual_matches = generate_evaluation_pairs(
        embeddings=embeddings,
        labels=labels,
        num_pairs=num_pairs,
        seed=seed,
    )

    # Calculate verification metrics from pair distances and match labels
    # another function from metrics.py
    metrics = evaluate_verification(
        distances=distances,
        actual_matches=actual_matches,
    )

    return metrics


class _EpochRecord(TypedDict):
    """Describe the internal result returned for one epoch by train()."""

    epoch: int  # epoch number
    train: dict[str, float | int]  # some training stats
    validation: VerificationMetrics  # validation metrics
    is_best: bool  # True if the val eer was the lowest so far


def train(
    model: FaceEmbeddingNet,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    loss_fn: TripletMarginLoss,
    device: torch.device,
    epochs: int,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
    num_val_pairs: int = 1000,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    mining_strategy: MiningStrategy = "semi_hard",
) -> list[_EpochRecord]:
    """Train and validate the face embedding model over multiple epochs.

    The best checkpoint is selected using the lowest validation EER.

    Args:
        model: Face embedding model to train.
        train_loader: DataLoader yielding training images and identity labels.
        val_loader: DataLoader yielding validation images and identity labels.
        optimizer: Optimizer used to update model parameters.
        loss_fn: Triplet loss used during training.
        device: Device used for training and validation.
        epochs: Number of training epochs.
        margin: Mining margin. Must match the loss margin.
        fallback: Strategy used when no semi-hard negative is available.
        num_val_pairs: Number of pairs sampled for validation.
        seed: Random seed used to sample validation pairs.
        checkpoint_path: Optional path where the best checkpoint is saved.
        mining_strategy: Strategy to find the training triplets.

    Returns:
        Training history with one dictionary per completed epoch.

    Raises:
        ValueError: If epochs is not positive or if training or validation
            cannot be completed.
    """
    if epochs <= 0:
        raise ValueError("The number of epochs must be positive.")

    # create a list of dictionaries to save metrics from each epoch
    history: list[_EpochRecord] = []
    # a variable used to select the best checkpoint
    best_eer = float("inf")

    # train the model for the given number of epochs
    for epoch in tqdm(range(1, epochs + 1), desc="Training", unit="epoch"):
        train_stats = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            margin=margin,
            fallback=fallback,
            mining_strategy=mining_strategy,
        )

        # then validate the model after each training epoch
        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            device=device,
            num_pairs=num_val_pairs,
            seed=seed,
        )

        # check if the new EER after training epoch is the best so far
        is_best = val_metrics.eer < best_eer

        # save metrics from each epoch training and validation cycle
        history.append(
            {
                "epoch": epoch,
                "train": train_stats,
                "validation": val_metrics,
                "is_best": is_best,
            }
        )

        # check if the new EER was lower than the former best
        if is_best:
            best_eer = val_metrics.eer  # update, if it was

            # if the EER was lower and we know, where to save the best checkpoint
            if checkpoint_path is not None:
                path = Path(checkpoint_path)  # path to the file to save the checkpoint
                # make sure the parent dir exists, create it if does not exist yet
                path.parent.mkdir(parents=True, exist_ok=True)

                # save the best checkpoint and its metadata under the given Path
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "validation_eer": best_eer,
                        "margin": margin,
                        "fallback": fallback,
                        "mining_strategy": mining_strategy,
                    },
                    path,
                )

        # print the metrics for each epoch
        # use tqdm.write instead of print to avoid disturbing the progress bar
        tqdm.write(
            f"Epoch {epoch}/{epochs} | "
            f"train loss: {train_stats['mean_loss']:.4f} | "
            f"val EER: {val_metrics.eer:.4f} | "
            f"val AUC: {val_metrics.auc:.4f}"
        )

    # return training and validation metrics for each epoch
    return history


def history_to_csv(
    history: list[EpochStats],
    path: str | Path,
) -> Path:
    """Save epoch statistics to a CSV file.

    Args:
        history: Training statistics from MetricTrainer.fit().
        path: Destination CSV file.

    Returns:
        Path to the saved CSV file.
    """
    path = Path(path)  # make sure the path is a Path object
    # make sure the parent dir exists, create it if does not exist yet
    path.parent.mkdir(parents=True, exist_ok=True)

    # field names of a Dataclass object
    column_names = [field.name for field in fields(EpochStats)]

    # open the file from path in "w" mode (create new fie)
    with path.open("w", newline="", encoding="utf-8") as file:
        # create a writer working on the csv file, with column_names
        writer = csv.DictWriter(file, fieldnames=column_names)
        # fieldsnames in the first row
        writer.writeheader()
        # saves the results from each epoch in subsequent rows
        writer.writerows(asdict(stats) for stats in history)

    # return path after saving the file at path
    return path


# this is wrapper to my training functions to make it consistend with notebook 02 docs
class MetricTrainer:
    """Train a face embedding model and return structured epoch statistics."""

    def __init__(
        self,
        model: FaceEmbeddingNet,
        optimizer: torch.optim.Optimizer,
        loss_fn: TripletMarginLoss,
        device: torch.device,
    ) -> None:
        """Initialize the trainer with a model, optimizer, loss and device."""

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

    def fit(
        self,
        train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        epochs: int,
        fallback: Literal["hardest", "none"] = "hardest",
        num_val_pairs: int = 1000,
        seed: int = 42,
        checkpoint_path: str | Path | None = None,
        mining_strategy: MiningStrategy = "semi_hard",
    ) -> list[EpochStats]:
        """Run training and save its history in a list EpochStats objects."""

        # run the training and save its metrics
        history = train(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=self.optimizer,
            loss_fn=self.loss_fn,
            device=self.device,
            epochs=epochs,
            margin=self.loss_fn.margin,
            fallback=fallback,
            num_val_pairs=num_val_pairs,
            seed=seed,
            checkpoint_path=checkpoint_path,
            mining_strategy=mining_strategy,
        )

        epoch_stats: list[EpochStats] = []

        # rewrite the metrics from history dict to the desired format
        for record in history:
            # epoch training statistics from train function
            training = record["train"]
            # epoch validation statistics from validate function
            validation = record["validation"]

            # assign the values for each epoch
            epoch_stats.append(
                # save them as EpochStats records
                EpochStats(
                    train_loss=training["mean_loss"],  # mean loss on training epoch
                    active_triplets_ratio=(
                        # fraction of triplets with contribution to the loss
                        training["active_triplets"] / training["total_triplets"]
                    ),
                    # Highest binary classification accuracy across candidate thresholds.
                    val_accuracy=validation.best_accuracy,  # best acc across val thresholds
                    val_auc=validation.auc,  # auc at given epoch
                    val_eer=validation.eer,  # eer at given epoch
                    # mean dist btwn photos in neg pairs - mean dist btwn phootos in pos pairs
                    val_margin=validation.mean_neg_dist - validation.mean_pos_dist,
                    epoch=record["epoch"],  # epoch number
                    is_best=record["is_best"],  # whether the eer was the best so far
                    # ie. if the best checkpoint was updated
                )
            )

        return epoch_stats
