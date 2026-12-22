from collections.abc import Iterable

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from scripts.lab4.statistics import DistributionStats

import pandas as pd

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def detect_unknown_categories(
    frame: pd.DataFrame,
    categorical_categories: dict[str, list[str]],
) -> BoolArray:
    """Определяет строки с неизвестными категориальными значениями."""

    unknown = np.zeros(len(frame), dtype=np.bool_)

    for column, known_categories in categorical_categories.items():
        if column not in frame.columns:
            raise ValueError(f"Отсутствует категориальный признак: {column}")

        values = frame[column].astype("string")

        column_unknown = (values.notna() & ~values.isin(known_categories)).to_numpy(
            dtype=np.bool_
        )

        unknown |= column_unknown

    return unknown


@dataclass
class ValidatorParameters:
    """Parameters fitted from the training feature distribution."""

    mean: FloatArray
    covariance: FloatArray
    regularized_covariance: FloatArray
    inverse_covariance: FloatArray
    distance_threshold: float
    confidence_threshold: float
    label_confidence_threshold: float


@dataclass
class ValidationResult:
    """Validation decisions and diagnostic values."""

    accepted: BoolArray
    distances: FloatArray
    confidence: FloatArray
    predicted_labels: NDArray[np.int64]
    unknown_input: BoolArray
    low_confidence: BoolArray
    excessive_distance: BoolArray
    label_mismatch: BoolArray
    rejection_score: FloatArray


class FeatureSpaceValidator:
    """Validates samples using Mahalanobis distance and model confidence."""

    def __init__(
        self,
        parameters: ValidatorParameters,
    ) -> None:
        self.parameters = parameters

    @staticmethod
    def calculate_distances(
        X: np.ndarray,
        mean: np.ndarray,
        inverse_covariance: np.ndarray,
    ) -> FloatArray:
        """Calculates Mahalanobis distances for a feature matrix."""

        array = np.asarray(X, dtype=np.float64)

        if array.ndim != 2:
            raise ValueError("X must be a two-dimensional array")

        if array.shape[1] != mean.shape[0]:
            raise ValueError("Feature dimensions do not match")

        if not np.isfinite(array).all():
            raise ValueError("X contains non-finite values")

        centered = array - mean

        squared_distances = np.einsum(
            "ij,jk,ik->i",
            centered,
            inverse_covariance,
            centered,
        )

        return np.sqrt(np.maximum(squared_distances, 0.0))

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        statistics: DistributionStats,
        covariance_regularization: float,
        distance_quantile: float,
        confidence_threshold: float,
        label_confidence_threshold: float,
    ) -> "FeatureSpaceValidator":
        """Fits validator parameters using training data only."""

        array = np.asarray(X_train, dtype=np.float64)

        if array.ndim != 2:
            raise ValueError("X_train must be a two-dimensional array")

        if array.shape[0] != statistics.count:
            raise ValueError("Training sample count does not match statistics")

        if array.shape[1] != statistics.mean.shape[0]:
            raise ValueError("Training feature dimensions do not match")

        if not np.isfinite(array).all():
            raise ValueError("X_train contains non-finite values")

        if covariance_regularization <= 0:
            raise ValueError("Covariance regularization must be positive")

        if not 0 < distance_quantile < 1:
            raise ValueError("Distance quantile must be between 0 and 1")

        if not 0 < confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be in (0, 1]")

        if not 0 < label_confidence_threshold <= 1:
            raise ValueError("Label confidence threshold must be in (0, 1]")

        covariance = statistics.covariance

        regularized_covariance = covariance + covariance_regularization * np.eye(
            covariance.shape[0], dtype=np.float64
        )

        inverse_covariance = np.linalg.inv(regularized_covariance)

        train_distances = cls.calculate_distances(
            array,
            statistics.mean,
            inverse_covariance,
        )

        distance_threshold = float(np.quantile(train_distances, distance_quantile))

        if distance_threshold <= 0:
            raise ValueError("Calculated distance threshold is not positive")

        parameters = ValidatorParameters(
            mean=statistics.mean.copy(),
            covariance=covariance.copy(),
            regularized_covariance=regularized_covariance,
            inverse_covariance=inverse_covariance,
            distance_threshold=distance_threshold,
            confidence_threshold=confidence_threshold,
            label_confidence_threshold=label_confidence_threshold,
        )

        return cls(parameters)

    @classmethod
    def fit_streaming(
        cls,
        train_chunks: Iterable[np.ndarray],
        statistics: DistributionStats,
        covariance_regularization: float,
        distance_quantile: float,
        confidence_threshold: float,
        label_confidence_threshold: float,
    ) -> "FeatureSpaceValidator":
        """Fits validator parameters using streamed traiing batchnes."""

        if covariance_regularization <= 0:
            raise ValueError("Covariance regularization must be positive")

        if not 0 < distance_quantile < 1:
            raise ValueError("Distance quantile must be between 0 and 1")

        if not 0 < confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be in (0, 1]")

        if not 0 < label_confidence_threshold <= 1:
            raise ValueError("Label confidence threshold must be in (0, 1]")

        covariance = np.asarray(
            statistics.covariance,
            dtype=np.float64,
        )
        mean = np.asarray(statistics.mean, dtype=np.float64)

        if covariance.shape != (mean.shape[0], mean.shape[0]):
            raise ValueError("Covariance dimensions do not match mean")

        regularized_covariance = covariance + covariance_regularization * np.eye(
            covariance.shape[0], dtype=np.float64
        )

        inverse_covariance = np.linalg.inv(regularized_covariance)

        distance_parts = []
        processed_samples = 0

        for chunk in train_chunks:
            distances = cls.calculate_distances(
                chunk,
                mean,
                inverse_covariance,
            )

            distance_parts.append(distances)
            processed_samples += len(distances)

        if processed_samples == 0:
            raise ValueError("Training stream is empty")

        if processed_samples != statistics.count:
            raise ValueError(
                "Training sample count does not match statistics: "
                f"{processed_samples} != {statistics.count}"
            )

        train_distances = np.concatenate(distance_parts)

        distance_threshold = float(np.quantile(train_distances, distance_quantile))

        if distance_threshold <= 0:
            raise ValueError("Calculated distance threshold is not positive")

        parameters = ValidatorParameters(
            mean=mean.copy(),
            covariance=covariance.copy(),
            regularized_covariance=regularized_covariance,
            inverse_covariance=inverse_covariance,
            distance_threshold=distance_threshold,
            confidence_threshold=confidence_threshold,
            label_confidence_threshold=label_confidence_threshold,
        )

        return cls(parameters)

    def validate(
        self,
        X: np.ndarray,
        probabilities: np.ndarray,
        labels: np.ndarray | None = None,
        invalid_input: np.ndarray | None = None,
    ) -> ValidationResult:
        """Evaluates samples and determines whether they should be accepted."""

        array = np.asarray(X, dtype=np.float64)
        probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)

        if array.ndim != 2:
            raise ValueError("X must be a two-dimensional array")

        sample_count = array.shape[0]

        if array.shape[1] != self.parameters.mean.shape[0]:
            raise ValueError("Feature dimensions do not match")

        if probabilities.shape[0] != sample_count:
            raise ValueError("Probability count does not match sample count")

        if not np.isfinite(array).all():
            raise ValueError("X contains non-finite values")

        if not np.isfinite(probabilities).all():
            raise ValueError("Probabilities contain non-finite values")

        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Probabilities must be between 0 and 1")

        distances = self.calculate_distances(
            array,
            self.parameters.mean,
            self.parameters.inverse_covariance,
        )

        confidence = np.maximum(probabilities, 1.0 - probabilities)
        predicted_labels = (probabilities >= 0.5).astype(np.int64)

        if invalid_input is None:
            unknown_input = np.zeros(sample_count, dtype=bool)
        else:
            unknown_input = np.asarray(
                invalid_input,
                dtype=bool,
            ).reshape(-1)

            if unknown_input.shape[0] != sample_count:
                raise ValueError("Invalid-input mask has incorrect length")

        excessive_distance = distances > self.parameters.distance_threshold

        low_confidence = confidence < self.parameters.confidence_threshold

        label_mismatch = np.zeros(sample_count, dtype=bool)

        if labels is not None:
            labels = np.asarray(labels).reshape(-1)

            if labels.shape[0] != sample_count:
                raise ValueError("Label count does not match sample count")

            if not np.isin(labels, [0, 1]).all():
                raise ValueError("Labels must contain only 0 and 1")

            label_mismatch = (
                confidence >= self.parameters.label_confidence_threshold
            ) & (labels.astype(np.int64) != predicted_labels)

        rejected = unknown_input | excessive_distance | low_confidence

        accepted = ~rejected

        # Continuous score for detecting out-of-distribution samples.
        distance_score = distances / self.parameters.distance_threshold

        confidence_denominator = 1.0 - self.parameters.confidence_threshold

        if confidence_denominator > 0:
            confidence_score = (1.0 - confidence) / confidence_denominator
        else:
            confidence_score = np.zeros(
                sample_count,
                dtype=np.float64,
            )

        rejection_score = np.maximum(
            distance_score,
            confidence_score,
        )

        rejection_score = np.maximum(
            rejection_score,
            unknown_input.astype(np.float64) * 2.0,
        )

        return ValidationResult(
            accepted=accepted,
            distances=distances,
            confidence=confidence,
            predicted_labels=predicted_labels,
            unknown_input=unknown_input,
            low_confidence=low_confidence,
            excessive_distance=excessive_distance,
            label_mismatch=label_mismatch,
            rejection_score=rejection_score,
        )
