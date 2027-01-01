"""Validated settings for the Lab 7 parallel inference and drift run."""

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "lab7.json"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeConfig(StrictModel):
    host: str
    port: int = Field(ge=1, le=65535)
    batch_limit: int = Field(ge=1, le=4096)
    max_workers: int = Field(ge=1)

    @model_validator(mode="after")
    def workers_fit_machine(self):
        available = os.cpu_count() or 1
        if self.max_workers > available:
            raise ValueError(
                f"max_workers={self.max_workers} превышает число ядер ({available})"
            )
        return self


class BenchmarkConfig(StrictModel):
    samples: int = Field(ge=1, le=4096)
    warmup_runs: int = Field(ge=1, le=20)
    repeats: int = Field(ge=2, le=100)
    workers: list[int] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_workers(self):
        if len(set(self.workers)) != len(self.workers):
            raise ValueError("Список workers не должен содержать дубликаты")
        if min(self.workers) < 1:
            raise ValueError("Число исполнителей должно быть положительным")
        return self


class DriftConfig(StrictModel):
    window_size: int = Field(ge=32)
    step: int = Field(ge=1)
    change_after_samples: int = Field(ge=1)
    psi_threshold: float = Field(gt=0)
    ks_threshold: float = Field(gt=0, le=1)
    prediction_psi_threshold: float = Field(gt=0)
    max_detection_windows: int = Field(ge=1)
    numeric_features: list[str] = Field(min_length=1)
    categorical_features: list[str] = Field(min_length=1)
    prediction_column: str

    @model_validator(mode="after")
    def validate_window(self):
        if self.step > self.window_size:
            raise ValueError("Шаг окна не может превышать размер окна")
        return self


class MLflowConfig(StrictModel):
    experiment_name: str
    tracking_uri: str


class Lab7Config(StrictModel):
    lab_number: Literal[7]
    variant: str = Field(pattern=r"^\d{2}$")
    dataset_path: str
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime: RuntimeConfig
    benchmark: BenchmarkConfig
    drift: DriftConfig
    mlflow: MLflowConfig

    @model_validator(mode="after")
    def validate_worker_limit(self):
        if max(self.benchmark.workers) > self.runtime.max_workers:
            raise ValueError("Бенчмарк просит больше исполнителей, чем разрешено")
        return self


def load_config(path: Path = DEFAULT_CONFIG) -> Lab7Config:
    with path.open("r", encoding="utf-8-sig") as stream:
        return Lab7Config.model_validate(json.load(stream))
