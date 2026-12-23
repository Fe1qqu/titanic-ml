"""Pydantic-схемы конфигурации генератора синтетических данных."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "lab5.json"


class StrictConfig(BaseModel):
    """Базовая строгая конфигурация."""

    model_config = ConfigDict(extra="forbid")


class DriftConfig(StrictConfig):
    """Настройки управляемого дрейфа."""

    mean_shift: float = Field(ge=-3.0, le=3.0)
    class_ratio: float | None = Field(default=None, gt=0.0, lt=1.0)
    label_flip_rate: float = Field(ge=0.0, le=1.0)
    seasonality_amplitude: float = Field(ge=0.0, le=3.0)
    seasonality_period: int = Field(ge=2, le=1000)


class GeneratorConfig(StrictConfig):
    """Параметры генерации синтетической выборки."""

    mode: Literal["similar", "random"]
    n_samples: int = Field(gt=0, le=1_000_000)
    random_state: int = Field(ge=0)
    drift: DriftConfig


class OutputSchemaConfig(StrictConfig):
    """Схема признаков выходного набора данных."""

    numeric_features: list[Literal["Age", "Fare", "SibSp", "Parch"]] = Field(
        min_length=1
    )

    categorical_features: list[Literal["Pclass", "Sex", "Embarked"]] = Field(
        min_length=1
    )

    target_column: Literal["Survived"]

    @model_validator(mode="after")
    def validate_unique_columns(self):
        """Проверить отсутствие повторяющихся столбцов."""

        columns = (
            self.numeric_features + self.categorical_features + [self.target_column]
        )

        if len(columns) != len(set(columns)):
            raise ValueError("Столбцы выходной схемы не должны повторяться.")

        return self


class OutputConfig(StrictConfig):
    """Настройки сохранения результатов."""

    format: Literal["csv"]
    output_dir: str = Field(min_length=1)
    data_schema: OutputSchemaConfig

    @model_validator(mode="after")
    def validate_output_path(self):
        """Проверить путь сохранения."""

        if not self.output_dir.strip():
            raise ValueError("Путь сохранения не может быть пустым.")

        return self


class Lab5Config(StrictConfig):
    """Полная конфигурация лабораторной работы № 5."""

    lab_number: Literal[5]
    variant: str = Field(pattern=r"^\d{2}$")
    dataset_path: str = Field(min_length=1)
    generator: GeneratorConfig
    output: OutputConfig


def load_config(
    path: Path = DEFAULT_CONFIG_PATH,
) -> Lab5Config:
    """Загрузить и проверить конфигурацию из JSON."""

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    return Lab5Config.model_validate(data)


if __name__ == "__main__":
    config = load_config()

    print("Конфигурация ЛР 5 успешно проверена.")
    print(config.model_dump_json(indent=2))
