"""Эксперимент по генерации и оценке синтетических данных для ЛР 5."""

import hashlib
from pathlib import Path

import pandas as pd

from scripts.lab5.config import load_config
from scripts.lab5.generator import generate_synthetic_data
from scripts.lab5.metrics import compare_datasets


def main():
    config = load_config()
    reference = pd.read_csv(config.dataset_path)

    schema = config.output.data_schema
    output_dir = Path(config.output.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    for mode in ("similar", "random"):
        generator_config = config.generator.model_copy(update={"mode": mode})
        mode_config = config.model_copy(update={"generator": generator_config})

        generated = generate_synthetic_data(
            reference,
            mode_config,
        )

        metrics = compare_datasets(
            reference,
            generated,
            schema.numeric_features,
            schema.categorical_features,
            schema.target_column,
        )
        metrics.insert(0, "mode", mode)
        all_metrics.append(metrics)

        output_path = output_dir / f"synthetic_{mode}.csv"
        generated.to_csv(
            output_path,
            index=False,
            lineterminator="\n",
            float_format="%.10g",
        )

        csv_bytes = output_path.read_bytes()
        file_hash = hashlib.sha256(csv_bytes).hexdigest()

        print(f"\nРежим: {mode}")
        print(f"Размер выборки: {generated.shape}")
        print(f"Файл: {output_path}")
        print(f"SHA-256: {file_hash}")
        print(metrics.round(4).to_string(index=False))

    metrics_path = output_dir / "synthetic_metrics.csv"
    pd.concat(all_metrics, ignore_index=True).to_csv(
        metrics_path,
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    )

    config_path = output_dir / "generator_config.json"
    config_path.write_text(
        config.model_dump_json(indent=4) + "\n",
        encoding="utf-8",
    )

    print("\nЭксперимент завершён.")
    print(f"Метрики: {metrics_path}")
    print(f"Конфигурация: {config_path}")


if __name__ == "__main__":
    main()
