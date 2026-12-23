import pytest
from pydantic import ValidationError

from scripts.lab5.config import Lab5Config, load_config


def test_valid_config_loads():
    config = load_config()

    assert config.lab_number == 5
    assert config.variant == "07"
    assert config.generator.mode in ("similar", "random")


def test_invalid_generator_mode_rejected():
    config = load_config().model_dump()
    config["generator"]["mode"] = "invalid"

    with pytest.raises(ValidationError):
        Lab5Config.model_validate(config)


def test_invalid_class_ratio_rejected():
    config = load_config().model_dump()
    config["generator"]["drift"]["class_ratio"] = 1.0

    with pytest.raises(ValidationError):
        Lab5Config.model_validate(config)


def test_invalid_mean_shift_rejected():
    config = load_config().model_dump()
    config["generator"]["drift"]["mean_shift"] = 5.0

    with pytest.raises(ValidationError):
        Lab5Config.model_validate(config)


def test_duplicate_schema_columns_rejected():
    config = load_config().model_dump()
    config["output"]["data_schema"]["numeric_features"] = [
        "Age",
        "Fare",
        "SibSp",
        "Parch",
        "Age",
    ]

    with pytest.raises(ValidationError):
        Lab5Config.model_validate(config)
