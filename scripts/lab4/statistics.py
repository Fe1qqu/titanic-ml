from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass
class DistributionStats:
    """Statistics describing a feature distribution."""

    count: int
    mean: FloatArray
    covariance: FloatArray
    minimum: FloatArray
    maximum: FloatArray


def _validate_array(X: np.ndarray) -> FloatArray:
    """Validates a feature matrix and converts it to float64."""

    array = np.asarray(X, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError("Feature data must be a two-dimensional array")

    if array.shape[0] < 2:
        raise ValueError("At least two samples are required")

    if array.shape[1] == 0:
        raise ValueError("Feature matrix must contain at least one feature")

    if not np.isfinite(array).all():
        raise ValueError("Feature matrix contains non-finite values")

    return array


def fit_full_statistics(X: np.ndarray) -> DistributionStats:
    """Calculates distribution statistics using the full dataset."""

    array = _validate_array(X)

    return DistributionStats(
        count=array.shape[0],
        mean=np.mean(array, axis=0),
        covariance=np.cov(array, rowvar=False, ddof=1),
        minimum=np.min(array, axis=0),
        maximum=np.max(array, axis=0),
    )


def fit_streaming_statistics(
    chunks: Iterable[np.ndarray],
) -> DistributionStats:
    """Calculates distribution statistics incrementally."""

    count = 0
    mean = None
    M2 = None
    minimum = None
    maximum = None

    for chunk in chunks:
        array = np.asarray(chunk, dtype=np.float64)

        if array.ndim != 2:
            raise ValueError("Each chunk must be a two-dimensional array")

        if array.shape[1] == 0:
            raise ValueError("Chunks must contain at least one feature")

        if not np.isfinite(array).all():
            raise ValueError("Chunk contains non-finite values")

        chunk_count = array.shape[0]

        if chunk_count == 0:
            continue

        chunk_mean = np.mean(array, axis=0)
        centered = array - chunk_mean
        chunk_M2 = centered.T @ centered

        chunk_minimum = np.min(array, axis=0)
        chunk_maximum = np.max(array, axis=0)

        if count == 0:
            count = chunk_count
            mean = chunk_mean
            M2 = chunk_M2
            minimum = chunk_minimum
            maximum = chunk_maximum
            continue

        if array.shape[1] != mean.shape[0]:
            raise ValueError("Chunks have inconsistent feature dimensions")

        delta = chunk_mean - mean
        total_count = count + chunk_count

        M2 = (
            M2 + chunk_M2 + np.outer(delta, delta) * (count * chunk_count / total_count)
        )

        mean = mean + delta * (chunk_count / total_count)
        count = total_count

        minimum = np.minimum(minimum, chunk_minimum)
        maximum = np.maximum(maximum, chunk_maximum)

    if count < 2:
        raise ValueError("At least two samples are required")

    return DistributionStats(
        count=count,
        mean=mean,
        covariance=M2 / (count - 1),
        minimum=minimum,
        maximum=maximum,
    )


def compare_statistics(
    full: DistributionStats,
    streaming: DistributionStats,
    tolerance: float = 1e-10,
) -> dict[str, float | bool]:
    """Compares full and streaming statistics."""

    if full.count != streaming.count:
        raise ValueError("Sample counts do not match")

    if full.mean.shape != streaming.mean.shape:
        raise ValueError("Feature dimensions do not match")

    differences = {
        "mean_max_abs_diff": float(np.max(np.abs(full.mean - streaming.mean))),
        "covariance_max_abs_diff": float(
            np.max(np.abs(full.covariance - streaming.covariance))
        ),
        "minimum_max_abs_diff": float(np.max(np.abs(full.minimum - streaming.minimum))),
        "maximum_max_abs_diff": float(np.max(np.abs(full.maximum - streaming.maximum))),
    }

    differences["within_tolerance"] = all(
        value <= tolerance for value in differences.values()
    )

    return differences
