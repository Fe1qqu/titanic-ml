import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "lab6.json"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelArchitecture(StrictModel):
    architecture: Literal["MLP"]
    hidden_dims: list[int] = Field(min_length=1)
    dropout: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def positive_hidden_dims(self):
        if any(size <= 0 for size in self.hidden_dims):
            raise ValueError("Размеры скрытых слоёв должны быть положительными")
        return self


class FeatureConfig(StrictModel):
    numeric: list[str] = Field(min_length=1)
    categorical: list[str] = Field(min_length=1)
    target: str


class RuntimeConfig(StrictModel):
    host: str
    port: int = Field(ge=1, le=65535)
    monitor_interval_seconds: float = Field(gt=0)
    load_requests_per_endpoint: int = Field(gt=0)


class MLflowConfig(StrictModel):
    experiment_name: str
    tracking_uri: str


class Lab6Config(StrictModel):
    lab_number: Literal[6]
    variant: str = Field(pattern=r"^\d{2}$")
    dataset_path: str
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_architecture: ModelArchitecture
    features: FeatureConfig
    input_ranges: dict[str, tuple[float, float]]
    categorical_values: dict[str, list[str | int]]
    runtime: RuntimeConfig
    mlflow: MLflowConfig

    @model_validator(mode="after")
    def validate_profile(self):
        if set(self.features.numeric) & set(self.features.categorical):
            raise ValueError("Числовые и категориальные признаки пересекаются")
        if set(self.input_ranges) != set(self.features.numeric):
            raise ValueError("Диапазоны должны быть заданы для всех числовых признаков")
        if set(self.categorical_values) != set(self.features.categorical):
            raise ValueError(
                "Категории должны быть заданы для всех категориальных признаков"
            )
        if any(
            not values or len(values) != len(set(values))
            for values in self.categorical_values.values()
        ):
            raise ValueError(
                "Списки допустимых категорий не должны быть пустыми или содержать дубликаты"
            )
        for name, (lower, upper) in self.input_ranges.items():
            if lower > upper:
                raise ValueError(f"Некорректный диапазон {name}")
        return self


def load_config(path: Path = DEFAULT_CONFIG) -> Lab6Config:
    with path.open("r", encoding="utf-8-sig") as stream:
        return Lab6Config.model_validate(json.load(stream))
