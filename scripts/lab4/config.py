import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "lab4.json"


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(StrictConfig):
    chunk_size: int = Field(gt=0)
    loading_modes: list[Literal["full", "streaming"]] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_loading_modes(self):
        if set(self.loading_modes) != {"full", "streaming"}:
            raise ValueError("Both loading modes, full and streaming, are required")

        if len(self.loading_modes) != len(set(self.loading_modes)):
            raise ValueError("Loading modes must not contain duplicates")

        return self


class ValidatorConfig(StrictConfig):
    profile: Literal["P1"]
    distance_method: Literal["mahalanobis"]

    covariance_regularization: float = Field(gt=0)
    distance_quantile: float = Field(gt=0, lt=1)
    confidence_threshold: float = Field(gt=0, le=1)
    label_confidence_threshold: float = Field(gt=0, le=1)
    max_false_rejection_rate: float = Field(ge=0, le=1)


class MLflowConfig(StrictConfig):
    experiment_name: str = Field(min_length=1)
    tracking_uri: str = Field(min_length=1)


class RuntimeConfig(StrictConfig):
    device: Literal["auto", "cpu", "cuda"]


class Lab4Config(StrictConfig):
    lab_number: Literal[4]
    variant: str = Field(pattern=r"^\d{2}$")

    dataset_path: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    checkpoint_path: str = Field(min_length=1)

    random_state: int = Field(ge=0)
    test_size: float = Field(gt=0, lt=1)
    validation_size: float = Field(gt=0, lt=1)

    numeric_features: list[str] = Field(min_length=1)
    categorical_features: list[str] = Field(min_length=1)

    data: DataConfig
    validator: ValidatorConfig
    mlflow: MLflowConfig
    runtime: RuntimeConfig

    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_features(self):
        numeric = set(self.numeric_features)
        categorical = set(self.categorical_features)

        if numeric & categorical:
            raise ValueError("Numeric and categorical features must not overlap")

        if self.target_column in numeric | categorical:
            raise ValueError("Target column must not be included in features")

        if len(numeric) != len(self.numeric_features):
            raise ValueError("Numeric features must not contain duplicates")

        if len(categorical) != len(self.categorical_features):
            raise ValueError("Categorical features must not contain duplicates")

        if any(not feature.strip() for feature in numeric | categorical):
            raise ValueError("Feature names must not be empty")

        if self.test_size + self.validation_size >= 1:
            raise ValueError(
                "The sum of test_size and validation_size must be less than 1"
            )

        return self


def load_config(
    path: Path = DEFAULT_CONFIG_PATH,
) -> Lab4Config:
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    config = Lab4Config.model_validate(data)

    dataset_path = PROJECT_ROOT / config.dataset_path
    checkpoint_path = PROJECT_ROOT / config.checkpoint_path

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    return config


if __name__ == "__main__":
    config = load_config()

    print("Lab 4 configuration successfully validated")
    print(f"Variant: {config.variant}")
    print(f"Profile: {config.validator.profile}")
    print(f"Distance method: {config.validator.distance_method}")
    print(f"Loading modes: {config.data.loading_modes}")
    print(f"Chunk size: {config.data.chunk_size}")
    print(f"Numeric features: {config.numeric_features}")
    print(f"Categorical features: {config.categorical_features}")
    print(f"Dataset: {config.dataset_path}")
    print(f"Checkpoint: {config.checkpoint_path}")
