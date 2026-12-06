"""Gallery enrollment, probe matching and threshold evaluation for SmartGate."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from src.models import FaceEmbeddingNet


@dataclass
class GateDecision:
    """Store the access decision and the closest reference for one probe."""

    accepted: bool
    closest_id: str
    squared_distance: float
    threshold: float


@dataclass
class ThresholdMetrics:
    """Store the validation or test results at one distance threshold."""

    threshold: float
    tar: float
    far: float
    frr: float
    balanced_accuracy: float


class SmartGate:
    """Compare probe images with an in-memory gallery of saved faces."""

    def __init__(
        self,
        model: FaceEmbeddingNet,
        transform: Callable[[Image.Image], torch.Tensor],
        device: torch.device,
    ) -> None:
        """Prepare the embedding model and initialize an empty gallery.

        Args:
            model: Model with the trained weights already loaded.
            transform: Deterministic image preprocessing from get_eval_transforms().
            device: Device on which to run the model.
        """
        self.device = device
        self.model = model.to(device)
        self.model.eval()  # we want to use the model already trained

        self.transform = transform

        # the gallery for added embeddings
        self.gallery_embeddings = torch.empty(
            (0, model.embedding_dim),
            device=self.device,
        )
        # names of the people correspondng to the gallery photos
        self.gallery_identities: list[str] = []

    def _embed_image(self, image_path: str | Path) -> torch.Tensor:
        """Load an image and extract its embedding.

        Args:
            image_path: Path to the image.

        Returns:
            A single embedding returned by the model (1, embedding_dim).
        """
        with Image.open(image_path) as image:
            image = image.convert("RGB")  # assures the image has 3 channel dims
            image_tensor = self.transform(image)  # preprocess the image

        # add extra dim for batch dimension: (3, H, W) -> (1, 3, H, W)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        # do not calculate gradients, do not use dropouts, freeze batchnorm, etc.
        self.model.eval()
        with torch.no_grad():
            embedding: torch.Tensor = self.model(image_tensor)  # extract embedding

        return embedding

    def add_person(self, identity: str, image_path: str | Path) -> None:
        """Add one reference image to the gallery under the given identity.

        Args:
            identity: Name of the added person.
            image_path: Path to that person's reference image.

        Each image has its own entry, so one identity can have several references.
        """
        # extract the photo embedding
        embedding = self._embed_image(image_path)

        # add the embedding to the gallery
        self.gallery_embeddings = torch.cat(
            (self.gallery_embeddings, embedding),
            dim=0,
        )
        # add the person's name to identity list
        self.gallery_identities.append(identity)

    def find_closest(self, image_path: str | Path) -> tuple[str, float]:
        """Find the nearest reference image from the gallery for a probe image.

        Args:
            image_path: Path to the probe image.

        Returns:
            The closest identity and its squared distance to the probe.

        Raises:
            ValueError: If the gallery is empty.
        """
        if self.gallery_embeddings.size(0) == 0:
            raise ValueError("Cannot match a probe! The gallery is empty.")

        # compute the embedding for the probe image
        probe_embedding = self._embed_image(image_path)

        # compute the squared distance to each gallery embedding
        distances = ((self.gallery_embeddings - probe_embedding) ** 2).sum(dim=1)

        # find the identity and distance of the closest gallery embedding
        closest_index = int(distances.argmin().item())  # idx of the closest embedding
        # the identity of the closest gallery embedding from the probe
        closest_identity = self.gallery_identities[closest_index]
        # the distance from the probe that closest gallery embedding
        closest_distance = float(distances[closest_index].item())

        return closest_identity, closest_distance

    def verify(self, image_path: str | Path, threshold: float) -> GateDecision:
        """Compare a probe with the gallery and decide whether to grant access.

        Args:
            image_path: Path to the probe image.
            threshold: Maximum squared distance for acceptance, inclusive.

        Returns:
            The access decision, nearest gallery identity, distance, and threshold.
        """
        # find the closest reference photo in the gallery
        identity, distance = self.find_closest(image_path)

        # accept the probe if the distance is below the threshold
        accepted = distance <= threshold

        return GateDecision(
            accepted=accepted,  # true if the person was accepted
            closest_id=identity,  # recognized identity
            # distance^2 from the closest reference embedding
            squared_distance=distance,
            threshold=threshold,  # the threshold at which the decision was taken
        )


def sweep_thresholds(
    authorized_distances: Iterable[float],
    impostor_distances: Iterable[float],
    thresholds: Iterable[float],
) -> list[ThresholdMetrics]:
    """Evaluate the gate at several thresholds using precomputed distances.

    Args:
        authorized_distances: Minimum squared gallery distance for each authorized probe.
        impostor_distances: Minimum squared gallery distance for each impostor probe.
        thresholds: Candidate distance thresholds.

    Returns:
        One result per threshold in input order. TAR and FAR are the fractions
        of accepted probes within their respective groups. FRR is 1 - TAR.

    Raises:
        ValueError: If any of the probe groups is empty.
    """
    # make sure the *_distances are lists
    authorized = list(authorized_distances)
    impostors = list(impostor_distances)

    if not authorized or not impostors:
        raise ValueError("Authorized and impostor distances must be non-empty.")

    results = []  # list for evaluation results for different thresholds
    for threshold in thresholds:
        # tar: fraction of accepted samples from the authorized set (should be accepted)
        tar = sum(distance <= threshold for distance in authorized) / len(authorized)
        # far: fraction of the accepted samples from the impostros set (should be refused)
        far = sum(distance <= threshold for distance in impostors) / len(impostors)

        # save the results for the candidate threshold as ThresholdMetrics object
        results.append(
            ThresholdMetrics(
                threshold=float(threshold),  # candidate threshold
                tar=tar,
                far=far,
                frr=1.0 - tar,
                # balanced accuracy is a measure telling how often the gate takes
                # correct decisions (accepts the authorized and refuses impostors)
                balanced_accuracy=(tar + 1.0 - far) / 2.0,
            )
        )

    return results


def select_operating_thresholds(
    results: Sequence[ThresholdMetrics],
    max_far: float = 0.05,
) -> tuple[ThresholdMetrics, ThresholdMetrics | None]:
    """Select the maximum balanced accuracy and high security operating points.

    Args:
        results: Metrics from the threshold sweep.
        max_far: Maximum allowed false acceptance rate for high security.

    Returns:
        The result with the highest balanced accuracy and the result with the
        largest threshold satisfying the FAR limit. The second result is None
        if no candidate meets that limit.

    Raises:
        ValueError: If the threshold sweep has no results.
    """
    if not results:
        raise ValueError("The threshold sweep has no results.")

    # find the threshold with the highest balanced accuracy
    best_balanced = max(results, key=lambda result: result.balanced_accuracy)

    # keep only the thresholds below the FAR limit
    secure = [result for result in results if result.far <= max_far]

    # select the largest threshold below the FAR limit and select
    # the one with highest threshold value from secure, return None if empty
    high_security = max(secure, key=lambda result: result.threshold, default=None)

    return best_balanced, high_security
