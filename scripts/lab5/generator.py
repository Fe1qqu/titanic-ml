"""Генерация синтетических табличных данных для ЛР 5."""

import numpy as np
import pandas as pd

from scripts.lab5.config import Lab5Config


def _sample_similar(
    reference: pd.DataFrame,
    n_samples: int,
    rng: np.random.Generator,
    columns: list[str],
) -> pd.DataFrame:
    """Сформировать выборку повторным семплированием реальных строк."""

    indices = rng.integers(0, len(reference), size=n_samples)
    return reference.iloc[indices][columns].reset_index(drop=True).copy()


def _sample_random(
    reference: pd.DataFrame,
    n_samples: int,
    rng: np.random.Generator,
    numeric_features: list[str],
    categorical_features: list[str],
    target_column: str,
) -> pd.DataFrame:
    """Независимо сгенерировать признаки в диапазонах исходных данных."""

    result = pd.DataFrame(index=range(n_samples))

    for column in numeric_features:
        source = reference[column].dropna()

        minimum = source.min()
        maximum = source.max()

        if column in ("SibSp", "Parch"):
            result[column] = rng.integers(
                int(minimum),
                int(maximum) + 1,
                size=n_samples,
            )
        else:
            result[column] = rng.uniform(
                minimum,
                maximum,
                size=n_samples,
            )

        missing_rate = reference[column].isna().mean()
        missing_mask = rng.random(n_samples) < missing_rate
        result.loc[missing_mask, column] = np.nan

    for column in categorical_features:
        source = reference[column].dropna()
        categories = source.unique()

        probabilities = (
            source.value_counts(normalize=True).reindex(categories).to_numpy()
        )

        result[column] = rng.choice(
            categories,
            size=n_samples,
            p=probabilities,
        )

        missing_rate = reference[column].isna().mean()
        missing_mask = rng.random(n_samples) < missing_rate
        result.loc[missing_mask, column] = np.nan

    target_values = reference[target_column].dropna()
    target_categories = target_values.unique()
    target_probabilities = (
        target_values.value_counts(normalize=True).reindex(target_categories).to_numpy()
    )

    result[target_column] = rng.choice(
        target_categories,
        size=n_samples,
        p=target_probabilities,
    )

    return result


def _apply_class_ratio(
    data: pd.DataFrame,
    target_column: str,
    positive_ratio: float | None,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """???????? ???? ?????????????? ?????? ????????? ???????? ?????."""

    if positive_ratio is None:
        return data

    positive = data[data[target_column] == 1]
    negative = data[data[target_column] == 0]

    if positive.empty or negative.empty:
        raise ValueError(
            "??? ????????? ???? ??????? ? ??????? ?????? ?????????????? ??? ??????."
        )

    n_samples = len(data)
    n_positive = round(n_samples * positive_ratio)
    n_negative = n_samples - n_positive

    positive_indices = rng.choice(
        positive.index.to_numpy(),
        size=n_positive,
        replace=True,
    )
    negative_indices = rng.choice(
        negative.index.to_numpy(),
        size=n_negative,
        replace=True,
    )

    selected_indices = np.concatenate([positive_indices, negative_indices])
    rng.shuffle(selected_indices)

    return data.loc[selected_indices].reset_index(drop=True)


def _apply_mean_shift(
    data: pd.DataFrame,
    reference: pd.DataFrame,
    numeric_features: list[str],
    shift: float,
) -> None:
    """Сдвинуть средние числовых признаков на заданное число std."""

    if shift == 0:
        return

    for column in numeric_features:
        std = reference[column].std()

        if pd.isna(std) or std == 0:
            continue

        data[column] = data[column] + shift * std
        data[column] = data[column].clip(
            lower=reference[column].min(),
            upper=reference[column].max(),
        )

        if column in ("SibSp", "Parch"):
            data[column] = data[column].round().astype("Int64")


def _apply_seasonality(
    data: pd.DataFrame,
    reference: pd.DataFrame,
    numeric_features: list[str],
    amplitude: float,
    period: int,
) -> None:
    """Добавить искусственную периодическую компоненту."""

    if amplitude == 0:
        return

    positions = np.arange(len(data))
    seasonal_signal = np.sin(2 * np.pi * positions / period)

    for column in numeric_features:
        std = reference[column].std()

        if pd.isna(std) or std == 0:
            continue

        adjustment = amplitude * std * seasonal_signal

        data[column] = data[column] + adjustment
        data[column] = data[column].clip(
            lower=reference[column].min(),
            upper=reference[column].max(),
        )

        if column in ("SibSp", "Parch"):
            data[column] = data[column].round().astype("Int64")


def _apply_label_flip(
    data: pd.DataFrame,
    target_column: str,
    flip_rate: float,
    rng: np.random.Generator,
) -> None:
    """Случайно инвертировать заданную долю целевых меток."""

    if flip_rate == 0:
        return

    mask = rng.random(len(data)) < flip_rate
    data.loc[mask, target_column] = 1 - data.loc[mask, target_column]


def generate_synthetic_data(
    reference: pd.DataFrame,
    config: Lab5Config,
) -> pd.DataFrame:
    """Сформировать синтетический набор по заданной конфигурации."""

    schema = config.output.data_schema

    numeric_features = schema.numeric_features
    categorical_features = schema.categorical_features
    target_column = schema.target_column

    columns = numeric_features + categorical_features + [target_column]

    missing_columns = set(columns) - set(reference.columns)

    if missing_columns:
        raise ValueError(
            f"В исходном наборе отсутствуют столбцы: {sorted(missing_columns)}"
        )

    if reference.empty:
        raise ValueError("Исходный набор данных пуст.")

    rng = np.random.default_rng(config.generator.random_state)

    if config.generator.mode == "similar":
        data = _sample_similar(
            reference,
            config.generator.n_samples,
            rng,
            columns,
        )
    else:
        data = _sample_random(
            reference,
            config.generator.n_samples,
            rng,
            numeric_features,
            categorical_features,
            target_column,
        )

    drift = config.generator.drift

    data = _apply_class_ratio(
        data,
        target_column,
        drift.class_ratio,
        rng,
    )

    _apply_mean_shift(
        data,
        reference,
        numeric_features,
        drift.mean_shift,
    )

    _apply_seasonality(
        data,
        reference,
        numeric_features,
        drift.seasonality_amplitude,
        drift.seasonality_period,
    )

    _apply_label_flip(
        data,
        target_column,
        drift.label_flip_rate,
        rng,
    )

    return data[columns].reset_index(drop=True)
