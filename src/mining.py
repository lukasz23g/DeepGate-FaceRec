"""Online triplet mining strategies including Semi-Hard negative selection."""

from typing import Literal

import torch


def compute_pairwise_distances(embeddings: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Computes the (B, B) pairwise Euclidean distance matrix for embeddings.

    Args:
        embeddings: Tensor of shape ``(B, d)``.
        squared: If ``True``, returns squared Euclidean distances ``||u - v||^2``.
            If ``False``, returns Euclidean distances ``||u - v||``.

    Returns:
        Pairwise distance matrix of shape ``(B, B)`` with non-negative entries.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D tensor.
    """
    if embeddings.ndim != 2:
        raise ValueError("`embeddings` must be 2-dimensional tensor!")

    distances = torch.cdist(embeddings, embeddings, p=2)  # pairwise dist, p=2 is euclidean dist
    if squared:
        return distances**2
    else:
        return distances


def get_anchor_positive_and_negative_masks(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds boolean masks for valid positive and negative pairs in a batch.

    Args:
        labels: 1-D tensor of shape ``(B,)`` containing integer identity class IDs.

    Returns:
        A tuple ``(pos_mask, neg_mask)`` of ``(B, B)`` boolean tensors:
            - ``pos_mask[i, j]`` is ``True`` iff ``labels[i] == labels[j]`` and ``i != j``.
            - ``neg_mask[i, j]`` is ``True`` iff ``labels[i] != labels[j]``.

    Raises:
        ValueError: If ``labels`` is not a 1-D tensor.

    Notes:
        - **Self-pair exclusion:** Every sample has distance ``0`` to itself, so the
          diagonal ``(i == j)`` must be masked out of ``pos_mask``; otherwise every anchor
          would trivially pair with itself as an effortless positive.
    """
    if labels.ndim != 1:
        raise ValueError("labels must be a 1-dimensional tensor!")

    pos_mask = labels[:, None] == labels[None, :]  # (B, B), pos_mask with diag=True

    neg_mask = ~pos_mask  # now neg_mask is just negated pos_mask
    pos_mask.fill_diagonal_(False)  # set i==j as False (diagonal)

    return pos_mask, neg_mask


def mine_random_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a random negative for every valid anchor-positive pair.

    Args:
        embeddings: Embeddings (B, d).
        labels: Identity labels (B,).

    Returns:
        A tuple (anchors, positives, negatives), each of shape (M, d).
        Returns empty tensors of shape (0, d) if no triplets can be formed.

    Raises:
        ValueError: If the input shapes or devices do not match.
    """
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected embeddings (B, d) and labels (B,).")
    if embeddings.size(0) != labels.size(0):
        raise ValueError("Numbers of embeddings and labels are different.")
    if embeddings.device != labels.device:
        raise ValueError("Embeddings and labels must be on the same device.")
    if embeddings.size(0) == 0:  # in case there was no embeddings passed
        return embeddings, embeddings, embeddings

    # we do not need gradients here
    with torch.no_grad():
        pos_mask, neg_mask = get_anchor_positive_and_negative_masks(labels)

        # anchor-positive pairs
        anchor_indices, positive_indices = pos_mask.nonzero(as_tuple=True)

        # select pairs with anchors with at least one negative example
        has_negative = neg_mask.any(dim=1)[anchor_indices]
        anchor_indices = anchor_indices[has_negative]
        # remove also the invalid positive samples for those anchors
        positive_indices = positive_indices[has_negative]

        # if no valid triplets are left, return empty tensors (0, d)
        if anchor_indices.numel() == 0:
            return embeddings[:0], embeddings[:0], embeddings[:0]

        # draw random negative index for each anchor-positive pair
        negative_weights = neg_mask[anchor_indices].float()  # float for random draw
        # for each valid pair draw randomly a negative sample
        negative_indices = torch.multinomial(
            negative_weights,
            num_samples=1,
        ).reshape(-1)  # reshape (n, 1) -> (n,)

    # return selected triplets
    # selected samples come from original embeddings tensor
    return (
        embeddings[anchor_indices],
        embeddings[positive_indices],
        embeddings[negative_indices],
    )


def mine_semi_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online semi-hard negative triplets from a mini-batch.

    Triplets ``(anchor, positive, negative)=(a,p,n)`` are mined by iterating over
    all ordered positive pairs ``(a,p)`` in the provided batch,
    and selecting the negative ``n`` to be the hardest (closest to ``a``)
    among those lying inside the semi-hard margin band:

        D(a, p) < D(a, n) < D(a, p) + margin

    where ``D(., .)`` is the squared Euclidean distance.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.
        margin: Margin threshold ``alpha > 0`` matching ``TripletMarginLoss.margin``.
        fallback: Strategy when no negative lies strictly inside the semi-hard band:
            - ``'hardest'``: Selects the closest negative ``argmin_n D(a, n)`` across all
              negatives in the batch so every ``(a, p)`` pair yields a triplet.
            - ``'none'``: Skips the ``(a, p)`` pair (strict FaceNet semi-hard mining).

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
        is the number of mined triplets. Returns ``(0, d)`` tensors if no valid triplets
        can be formed.

    Raises:
        ValueError: If ``margin <= 0``, ``fallback`` is invalid, or batch dimensions mismatch.

    Notes:
        - **Three regimes of negatives for an anchor-positive pair ``(a, p)``:**
          1. *Hard negatives* (``D(a, n) <= D(a, p)``): Closer to the anchor than the
             positive is. Produces large gradients, which can destabilize early training
             if driven by mislabeled or heavily occluded faces.
          2. *Semi-hard negatives* (``D(a, p) < D(a, n) < D(a, p) + margin``): Further
             than the positive, yet still violating the margin. Provides steady, informative
             gradients without collapse.
          3. *Easy negatives* (``D(a, n) >= D(a, p) + margin``): Already satisfy the margin
             and produce zero loss/gradient in ``TripletMarginLoss``.
        - **Why PK sampling matters:** A batch needs at least two samples per identity
          (``K >= 2``) and at least two distinct identities (``P >= 2``) so that both
          ``pos_mask`` and ``neg_mask`` are non-empty.
        - Using loops here is acceptable.
    """
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be 2-dimensional tensor!")
    elif labels.ndim != 1:
        raise ValueError("Labels must be 1-dimensional tensor!")
    elif embeddings.size(0) != labels.size(0):
        raise ValueError(
            f"Embeddings shape: {embeddings.shape}"
            f" and labels shape: {labels.shape} do not match!"
        )
    elif margin <= 0:
        raise ValueError("Margin must be positive!")
    elif fallback not in ["hardest", "none"]:
        raise ValueError("Invalid fallback! Must be in ['hardest', 'none']!")

    if embeddings.size(0) == 0:  # trivial escape if batch is empty
        return embeddings, embeddings, embeddings

    # embeddings are from NNs, but no need for gradients here
    with torch.no_grad():
        # Squared distances and valid pair masks for the whole batch
        distances = compute_pairwise_distances(embeddings, squared=True)  # (B, B)
        pos_mask, neg_mask = get_anchor_positive_and_negative_masks(labels)  # 2x(B, B)

        # Indices of all valid anchor-positive pairs (order matters)
        a, p = pos_mask.nonzero(as_tuple=True)
        # a - idx along axis=0 where pos_mask==True -> anchors
        # p - idx along axis=1 where pos_mask==True -> positives
        # a[q] and p[q] form pair q
        d_ap = distances[a, p][:, None]  # (Q, 1) dist. for all anchor-positive pairs
        d_an = distances[a]  # (Q, B) dist. anchors to all batch samples
        is_negative = neg_mask[a]  # (Q, B) saples w/ label other than the anchor

        # Find negatives strictly inside the semi-hard margin
        # other labeled than anchors & further than d_ap & closer than d_ap+margin
        semi_hard = is_negative & (d_an > d_ap) & (d_an < d_ap + margin)

        # whether each anchor-positive pair has a semi-hard negative
        has_semi_hard = semi_hard.any(dim=1)

        # select the closest semi-hard negative for each anchor
        n = d_an.masked_fill(~semi_hard, torch.inf).argmin(dim=1)

        if fallback == "hardest":
            # Find the closest negative for each anchor (not necessarily semi-hard)
            closest = distances.masked_fill(~neg_mask, torch.inf).argmin(dim=1)

            # select semi-hard negative if exists, else select closest in general
            n = torch.where(has_semi_hard, n, closest[a])

            # # Keep pairs whose anchor has at least one negative
            keep = neg_mask.any(dim=1)[a]

        else:  # if fallback=="none"
            keep = has_semi_hard  # Skip pairs without a semi-hard negative

    # select anchors, positives and negatives, using masks
    return embeddings[a[keep]], embeddings[p[keep]], embeddings[n[keep]]


def mine_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the hardest positive and negative for each valid anchor.

    Args:
        embeddings: Embeddings (B, d).
        labels: Identity labels (B,).

    Returns:
        A tuple (anchors, positives, negatives), each of shape (M, d).
        Anchors without a valid positive or negative are skipped.

    Raises:
        ValueError: If the input shapes or devices do not match.
    """
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected embeddings (B, d) and labels (B,).")
    if embeddings.size(0) != labels.size(0):
        raise ValueError("Number of embeddings and labels are different!")
    if embeddings.device != labels.device:
        raise ValueError("Embeddings and labels must be on the same device.")
    if embeddings.size(0) == 0:  # trivial escape if batch is empty
        return embeddings, embeddings, embeddings

    # mining is deterministic, we do not need gradients here
    with torch.no_grad():
        # squared distances between each pair
        distances = compute_pairwise_distances(embeddings, squared=True)
        pos_mask, neg_mask = get_anchor_positive_and_negative_masks(labels)

        # keep anchors with valid both positive and negative sample
        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)

        # find the furthest positive for every anchor
        positive_indices = distances.masked_fill(
            ~pos_mask,
            -torch.inf,  # replace not-positives with -inf
        ).argmax(dim=1)  # look for the furthest positive

        # find the closest negative for every anchor
        negative_indices = distances.masked_fill(
            ~neg_mask,
            torch.inf,  # replace the non-negatives with +inf
        ).argmin(dim=1)  # select the closest negative

    # return selected triplets
    # selected samples come from original embeddings tensor
    return (
        embeddings[valid],
        embeddings[positive_indices[valid]],
        embeddings[negative_indices[valid]],
    )
