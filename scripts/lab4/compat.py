import torch

from scripts.lab3.config import (
    Lab3Config,
    ModelConfig,
    load_config as load_lab3_config,
)
from scripts.lab4.config import Lab4Config, PROJECT_ROOT


def build_lab3_config(config: Lab4Config) -> Lab3Config:
    """Builds a compatible Lab 3 configuration using Lab 4 settings."""

    checkpoint_path = PROJECT_ROOT / config.checkpoint_path

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("lab_number") != 3:
        raise ValueError("Checkpoint does not belong to Lab 3")

    if checkpoint.get("variant") != config.variant:
        raise ValueError("Checkpoint variant does not match Lab 4 variant")

    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format version")

    model_config = ModelConfig.model_validate(checkpoint["architecture"])

    base_config = load_lab3_config()
    data = base_config.model_dump()

    data.update(
        {
            "variant": config.variant,
            "dataset_path": config.dataset_path,
            "target_column": config.target_column,
            "random_state": config.random_state,
            "test_size": config.test_size,
            "validation_size": config.validation_size,
            "numeric_features": config.numeric_features,
            "categorical_features": config.categorical_features,
            "model": model_config.model_dump(),
        }
    )

    data["data"]["chunk_size"] = config.data.chunk_size
    data["data"]["loading_modes"] = config.data.loading_modes
    data["runtime"]["device"] = config.runtime.device

    return Lab3Config.model_validate(data)
