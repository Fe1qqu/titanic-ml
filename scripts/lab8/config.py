from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AlertThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drift_psi: float = Field(gt=0)
    validator_accuracy: float = Field(gt=0, le=1)
    service_error_rate: float = Field(ge=0, le=1)
    cooldown_seconds: int = Field(ge=0)


class Lab8Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: str = Field(pattern=r"^\d{2}$")
    real_data: str
    synthetic_data: str
    generator_config: str
    output_dir: str
    source: Literal["real", "synthetic"] = "real"
    tracking_uri: str = "sqlite:///mlflow.db"
    random_state: int = Field(ge=0)
    alert_thresholds: AlertThresholds

    @classmethod
    def load(cls, path="configs/lab8.json"):
        import json

        path = Path(path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8-sig")))
