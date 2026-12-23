import numpy as np
import pandas as pd
import pytest

from scripts.lab5.config import load_config
from scripts.lab5.generator import generate_synthetic_data


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def reference(config):
    return pd.read_csv(config.dataset_path)


def config_with_drift(config, **changes):
    drift = config.generator.drift.model_copy(update=changes)
    generator = config.generator.model_copy(update={"drift": drift})
    return config.model_copy(update={"generator": generator})


def test_class_ratio_changes_class_distribution(config, reference):
    test_config = config_with_drift(config, class_ratio=0.7)

    generated = generate_synthetic_data(reference, test_config)

    assert abs(generated["Survived"].mean() - 0.7) <= 1 / len(generated)


def test_mean_shift_changes_numeric_means(config, reference):
    baseline = generate_synthetic_data(reference, config)

    test_config = config_with_drift(config, mean_shift=1.0)
    shifted = generate_synthetic_data(reference, test_config)

    for column in ["Age", "Fare", "SibSp", "Parch"]:
        difference = shifted[column].mean() - baseline[column].mean()
        assert difference > 0


def test_label_flip_changes_target(config, reference):
    baseline = generate_synthetic_data(reference, config)

    test_config = config_with_drift(
        config,
        label_flip_rate=0.3,
    )
    flipped = generate_synthetic_data(reference, test_config)

    changed = (baseline["Survived"] != flipped["Survived"]).sum()

    assert 200 <= changed <= 330


def test_seasonality_changes_numeric_values(config, reference):
    baseline = generate_synthetic_data(reference, config)

    test_config = config_with_drift(
        config,
        seasonality_amplitude=1.0,
    )
    seasonal = generate_synthetic_data(reference, test_config)

    for column in ["Age", "Fare", "SibSp", "Parch"]:
        assert not np.allclose(
            baseline[column].to_numpy(dtype=float),
            seasonal[column].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_seasonality_follows_periodic_signal(config, reference):
    baseline = generate_synthetic_data(reference, config)

    test_config = config_with_drift(
        config,
        seasonality_amplitude=1.0,
    )
    seasonal = generate_synthetic_data(reference, test_config)

    signal = np.sin(
        2 * np.pi * np.arange(len(seasonal)) / config.generator.drift.seasonality_period
    )

    delta = seasonal["Age"] - baseline["Age"]
    valid = delta.notna()

    correlation = np.corrcoef(
        signal[valid],
        delta[valid],
    )[0, 1]

    assert correlation > 0.5


def test_class_ratio_rejects_single_class_reference(config, reference):
    reference["Survived"] = 1

    test_config = config_with_drift(
        config,
        class_ratio=0.7,
    )

    with pytest.raises(ValueError):
        generate_synthetic_data(reference, test_config)
