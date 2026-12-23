"""Метрики сравнения реальных и синтетических данных."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_numeric_psi(
    reference: pd.Series,
    generated: pd.Series,
    bins: int = 10,
) -> float:
    """Рассчитать PSI для числового признака."""

    reference = reference.dropna().astype(float)
    generated = generated.dropna().astype(float)

    if reference.empty or generated.empty:
        return float("nan")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(reference.quantile(quantiles).to_numpy())

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)
    generated_counts, _ = np.histogram(generated, bins=edges)

    reference_pct = reference_counts / reference_counts.sum()
    generated_pct = generated_counts / generated_counts.sum()

    epsilon = 1e-6
    reference_pct = np.clip(reference_pct, epsilon, None)
    generated_pct = np.clip(generated_pct, epsilon, None)

    return float(
        np.sum((generated_pct - reference_pct) * np.log(generated_pct / reference_pct))
    )


def calculate_categorical_psi(
    reference: pd.Series,
    generated: pd.Series,
) -> float:
    """Рассчитать PSI для категориального признака."""

    def normalize_category(value):
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)) and value.is_integer():
            return str(int(value))
        return str(value)

    reference = reference.dropna().map(normalize_category)
    generated = generated.dropna().map(normalize_category)

    if reference.empty or generated.empty:
        return float("nan")

    categories = sorted(set(reference.unique()) | set(generated.unique()))

    reference_pct = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    generated_pct = (
        generated.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    epsilon = 1e-6
    reference_pct = np.clip(reference_pct, epsilon, None)
    generated_pct = np.clip(generated_pct, epsilon, None)

    return float(
        np.sum((generated_pct - reference_pct) * np.log(generated_pct / reference_pct))
    )


def calculate_ks(
    reference: pd.Series,
    generated: pd.Series,
) -> tuple[float, float]:
    """Рассчитать статистику и p-value KS-теста."""

    reference = reference.dropna().astype(float)
    generated = generated.dropna().astype(float)

    if reference.empty or generated.empty:
        return float("nan"), float("nan")

    result = ks_2samp(reference, generated, method="asymp")

    return float(result.statistic), float(result.pvalue)


def compare_datasets(
    reference: pd.DataFrame,
    generated: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_column: str,
) -> pd.DataFrame:
    """Сформировать таблицу метрик различия выборок."""

    records = []

    for column in numeric_features:
        psi = calculate_numeric_psi(
            reference[column],
            generated[column],
        )
        ks_statistic, ks_pvalue = calculate_ks(
            reference[column],
            generated[column],
        )

        records.append(
            {
                "feature": column,
                "feature_type": "numeric",
                "psi": psi,
                "ks_statistic": ks_statistic,
                "ks_pvalue": ks_pvalue,
            }
        )

    for column in categorical_features:
        psi = calculate_categorical_psi(
            reference[column],
            generated[column],
        )

        records.append(
            {
                "feature": column,
                "feature_type": "categorical",
                "psi": psi,
                "ks_statistic": np.nan,
                "ks_pvalue": np.nan,
            }
        )

    target_psi = calculate_categorical_psi(
        reference[target_column],
        generated[target_column],
    )

    records.append(
        {
            "feature": target_column,
            "feature_type": "target",
            "psi": target_psi,
            "ks_statistic": np.nan,
            "ks_pvalue": np.nan,
        }
    )

    return pd.DataFrame(records)
