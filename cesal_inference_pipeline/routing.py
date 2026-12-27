"""Mahalanobis uncertainty routing: the share of test blocks whose Q-BAT
score vectors lie closest to the threshold vector is escalated to the cloud BAT."""
import logging
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import euclidean, mahalanobis


def compute_inv_cov(train_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Covariance of the reference scores [n_samples, n_models] and its inverse (the
    pipeline uses the edge test block scores)."""
    cov_matrix = np.cov(train_scores, rowvar=False)
    inv_covmat = np.linalg.inv(cov_matrix)
    logging.debug("Covariance matrix computed from %d score vectors", train_scores.shape[0])
    return cov_matrix, inv_covmat


def select_indices_by_distance(
    test_scores: np.ndarray,
    thresholds: np.ndarray,
    inv_covmat: Optional[np.ndarray],
    distance_type: str = "ma",
    tolerance: float = 0.1,
) -> List[int]:
    """Sorted indices of the ``tolerance`` fraction of test samples closest to the
    threshold point, by Euclidean ('eu') or Mahalanobis ('ma', needs inv_covmat) distance."""
    threshold_point = np.asarray(thresholds, dtype=float).reshape(-1)
    samples = np.asarray(test_scores, dtype=float)

    if samples.shape[1] != threshold_point.shape[0]:
        raise ValueError(
            f"Dimension mismatch: test_scores has {samples.shape[1]} dims, "
            f"thresholds has {threshold_point.shape[0]} dims",
        )

    if distance_type == "ma" and inv_covmat is None:
        raise ValueError("inv_covmat must be provided when distance_type is 'ma'")

    all_distances: List[Tuple[int, float]] = []
    for i, sample in enumerate(samples):
        if distance_type == "eu":
            dist = euclidean(sample, threshold_point)
        elif distance_type == "ma":
            dist = mahalanobis(sample, threshold_point, inv_covmat)
        else:
            raise ValueError(f"Invalid distance type '{distance_type}'. Use 'eu' or 'ma'.")
        all_distances.append((i, float(dist)))

    all_distances.sort(key=lambda x: x[1])

    num_select = max(int(len(all_distances) * tolerance), 0)
    selected_indices = sorted(idx for idx, _ in all_distances[:num_select])

    logging.debug(
        "Total test samples: %d  |  tolerance: %.4f  |  selected: %d",
        len(all_distances), tolerance, len(selected_indices),
    )

    return selected_indices
