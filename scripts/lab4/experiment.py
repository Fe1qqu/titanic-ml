from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections.abc import Iterator

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from scripts.lab3.data import (
    FullDataBundle,
    SplitIndices,
    TabularPreprocessor,
    load_full_data,
    load_split_indices,
    make_full_loader,
    make_streaming_loader,
    prepare_streaming_preprocessor,
)
from scripts.lab3.experiment import load_checkpoint_model
from scripts.lab3.evaluation import predict_loader

from scripts.lab4.config import (
    Lab4Config,
    PROJECT_ROOT,
    load_config,
)
from scripts.lab4.compat import build_lab3_config
from scripts.lab4.statistics import (
    DistributionStats,
    compare_statistics,
    fit_full_statistics,
    fit_streaming_statistics,
)
from scripts.lab4.validator import (
    FeatureSpaceValidator,
    detect_unknown_categories,
)

from scripts.lab3.config import Lab3Config


def resolve_device(device: str) -> torch.device:
    """Определяет устройство выполнения."""

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("В конфигурации указан CUDA, но CUDA недоступна")

    return torch.device(device)


def iter_raw_chunks(
    config: Lab3Config,
    indices: np.ndarray,
) -> Iterator[pd.DataFrame]:
    """Последовательно читает из CSV строки с заданными индексами."""

    dataset_path = PROJECT_ROOT / config.dataset_path

    columns = (
        config.numeric_features + config.categorical_features + [config.target_column]
    )

    selected_indices = np.asarray(indices, dtype=np.int64)
    offset = 0

    for chunk in pd.read_csv(
        dataset_path,
        usecols=columns,
        chunksize=config.data.chunk_size,
    ):
        global_indices = np.arange(
            offset,
            offset + len(chunk),
        )

        mask = np.isin(global_indices, selected_indices)
        selected = chunk.iloc[mask]

        offset += len(chunk)

        if not selected.empty:
            yield selected


def load_raw_rows(
    config: Lab3Config,
    indices: np.ndarray,
) -> pd.DataFrame:
    """Загружает исходные строки в порядке переданных индексов."""

    chunks = list(iter_raw_chunks(config, indices))

    if not chunks:
        raise ValueError("Не удалось загрузить исходные строки")

    frame = pd.concat(chunks, ignore_index=True)

    if len(frame) != len(indices):
        raise ValueError(
            "Количество загруженных строк не совпадает "
            "с количеством запрошенных индексов"
        )

    return frame


def prepare_full_mode(
    config: Lab3Config,
    splits: SplitIndices,
) -> tuple[FullDataBundle, DistributionStats]:
    """Подготавливает данные и статистики в полном режиме."""

    bundle = load_full_data(
        config,
        splits=splits,
    )

    statistics = fit_full_statistics(bundle.X_train.astype(np.float64))

    return bundle, statistics


def prepare_streaming_mode(
    config: Lab3Config,
    splits: SplitIndices,
) -> tuple[TabularPreprocessor, DistributionStats]:
    """Подготавливает предобработчик и статистики потоковым способом."""

    preprocessor = prepare_streaming_preprocessor(
        config,
        splits,
    )

    def training_chunks() -> Iterator[np.ndarray]:
        for frame in iter_raw_chunks(config, splits.train):
            yield preprocessor.transform(frame).astype(np.float64)

    statistics = fit_streaming_statistics(training_chunks())

    return preprocessor, statistics


def fit_validator(
    mode: str,
    config: Lab4Config,
    lab3_config: Lab3Config,
    splits: SplitIndices,
    statistics: DistributionStats,
    full_bundle: FullDataBundle | None = None,
    streaming_preprocessor: TabularPreprocessor | None = None,
) -> FeatureSpaceValidator:
    """Обучает валидатор выбранным способом."""

    validator_config = config.validator

    if mode == "full":
        if full_bundle is None:
            raise ValueError("Для full-режима необходим FullDataBundle")

        return FeatureSpaceValidator.fit(
            X_train=full_bundle.X_train.astype(np.float64),
            statistics=statistics,
            covariance_regularization=(validator_config.covariance_regularization),
            distance_quantile=validator_config.distance_quantile,
            confidence_threshold=validator_config.confidence_threshold,
            label_confidence_threshold=(validator_config.label_confidence_threshold),
        )

    if mode == "streaming":
        if streaming_preprocessor is None:
            raise ValueError("Для streaming-режима необходим предобработчик")

        def training_chunks() -> Iterator[np.ndarray]:
            for frame in iter_raw_chunks(
                lab3_config,
                splits.train,
            ):
                yield streaming_preprocessor.transform(frame).astype(np.float64)

        return FeatureSpaceValidator.fit_streaming(
            train_chunks=training_chunks(),
            statistics=statistics,
            covariance_regularization=(validator_config.covariance_regularization),
            distance_quantile=validator_config.distance_quantile,
            confidence_threshold=validator_config.confidence_threshold,
            label_confidence_threshold=(validator_config.label_confidence_threshold),
        )

    raise ValueError(f"Неизвестный режим: {mode}")


def predict_validation(
    mode: str,
    config: Lab3Config,
    lab4_config: Lab4Config,
    splits: SplitIndices,
    device: torch.device,
    full_bundle: FullDataBundle | None = None,
    streaming_preprocessor: TabularPreprocessor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Получает вероятности модели на validation-выборке."""

    checkpoint_path = PROJECT_ROOT / lab4_config.checkpoint_path

    model = load_checkpoint_model(
        path=checkpoint_path,
        mode=mode,
        config=config,
        device=str(device),
    )

    if mode == "full":
        if full_bundle is None:
            raise ValueError("Для full-режима необходим FullDataBundle")

        loader = make_full_loader(
            X=full_bundle.X_validation,
            y=splits.y_validation,
            batch_size=config.training.batch_size,
            shuffle=False,
            seed=config.random_state,
            num_workers=config.runtime.num_workers,
        )

    elif mode == "streaming":
        if streaming_preprocessor is None:
            raise ValueError("Для streaming-режима необходим предобработчик")

        loader = make_streaming_loader(
            config=config,
            indices=splits.validation,
            preprocessor=streaming_preprocessor,
            shuffle=False,
        )

    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    targets, probabilities = predict_loader(
        model=model,
        loader=loader,
        device=device,
    )

    if not np.array_equal(targets, splits.y_validation):
        raise RuntimeError(f"Порядок целевых меток validation не совпадает: {mode}")

    if len(probabilities) != len(splits.validation):
        raise RuntimeError(f"Число предсказаний не совпадает с validation: {mode}")

    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"Предсказания содержат NaN или Inf: {mode}")

    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise RuntimeError(f"Вероятности вне диапазона [0, 1]: {mode}")

    return targets, probabilities


def predict_feature_matrix(
    X: np.ndarray,
    mode: str,
    config: Lab3Config,
    lab4_config: Lab4Config,
    device: torch.device,
) -> np.ndarray:
    """Получает вероятности MLP для произвольной матрицы признаков."""

    checkpoint_path = PROJECT_ROOT / lab4_config.checkpoint_path

    model = load_checkpoint_model(
        path=checkpoint_path,
        mode=mode,
        config=config,
        device=str(device),
    )

    array = np.asarray(X, dtype=np.float32)

    if array.ndim != 2:
        raise ValueError("Матрица признаков должна быть двумерной")

    if array.shape[1] != model.network[0].in_features:
        raise ValueError("Размерность признаков не соответствует модели")

    if not np.isfinite(array).all():
        raise ValueError("Матрица признаков содержит NaN или Inf")

    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(array), config.training.batch_size):
            batch = torch.as_tensor(
                array[start : start + config.training.batch_size],
                dtype=torch.float32,
                device=device,
            )

            logits = model(batch)
            batch_probabilities = torch.sigmoid(logits)

            probabilities.append(batch_probabilities.cpu().numpy())

    if not probabilities:
        raise ValueError("Матрица признаков пуста")

    return np.concatenate(probabilities).astype(np.float64)


def create_negative_samples(
    config: Lab3Config,
    splits: SplitIndices,
    preprocessor: TabularPreprocessor,
    sample_count: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Создаёт синтетические примеры для проверки отказа валидатора."""

    if sample_count <= 0:
        raise ValueError("sample_count должен быть положительным")

    validation_frame = load_raw_rows(
        config,
        splits.validation,
    )

    if len(validation_frame) < sample_count:
        raise ValueError("Недостаточно validation-примеров для генерации контролей")

    base_frame = validation_frame.iloc[:sample_count].copy()

    base_X = preprocessor.transform(base_frame).astype(np.float64)

    numeric_count = len(config.numeric_features)

    # 1. Смещение числовых признаков.
    mean_shift = base_X.copy()
    mean_shift[:, :numeric_count] += 5.0

    # 2. Числовые выбросы.
    outliers = base_X.copy()
    outliers[:, :numeric_count] = np.array(
        [10.0, 15.0, 10.0, 10.0],
        dtype=np.float64,
    )

    # 3. Неизвестные категориальные значения.
    unknown_frame = base_frame.copy()
    categorical_column = config.categorical_features[1]
    unknown_frame[categorical_column] = "unknown"

    unknown_mask = detect_unknown_categories(
        unknown_frame,
        preprocessor.categorical_categories,
    )

    unknown_X = preprocessor.transform(unknown_frame).astype(np.float64)

    X_negative = np.vstack(
        [
            mean_shift,
            outliers,
            unknown_X,
        ]
    )

    invalid_input = np.concatenate(
        [
            np.zeros(sample_count * 2, dtype=bool),
            unknown_mask,
        ]
    )

    negative_types = np.array(
        ["mean_shift"] * sample_count
        + ["numeric_outliers"] * sample_count
        + ["unknown_categories"] * sample_count
    )

    if X_negative.shape[0] != sample_count * 3:
        raise RuntimeError("Неверное количество отрицательных примеров")

    if invalid_input.sum() != sample_count:
        raise RuntimeError("Не все неизвестные категории обнаружены")

    return X_negative, invalid_input, negative_types


def evaluate_validator(
    validator: FeatureSpaceValidator,
    X_own: np.ndarray,
    probabilities_own: np.ndarray,
    X_negative: np.ndarray,
    probabilities_negative: np.ndarray,
    invalid_negative: np.ndarray,
    negative_types: np.ndarray,
) -> tuple[dict[str, float | int], object, object]:
    """Оценивает валидатор на собственных и синтетических данных."""

    from sklearn.metrics import precision_score, recall_score

    own_result = validator.validate(
        X=X_own,
        probabilities=probabilities_own,
    )

    negative_result = validator.validate(
        X=X_negative,
        probabilities=probabilities_negative,
        invalid_input=invalid_negative,
    )

    y_true = np.concatenate(
        [
            np.zeros(len(X_own), dtype=np.int64),
            np.ones(len(X_negative), dtype=np.int64),
        ]
    )

    y_pred = np.concatenate(
        [
            ~own_result.accepted,
            ~negative_result.accepted,
        ]
    ).astype(np.int64)

    y_score = np.concatenate(
        [
            own_result.rejection_score,
            negative_result.rejection_score,
        ]
    )

    metrics: dict[str, float | int] = {
        "own_samples": len(X_own),
        "foreign_samples": len(X_negative),
        "rejected_own": int((~own_result.accepted).sum()),
        "rejected_foreign": int((~negative_result.accepted).sum()),
        "rejection_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "rejection_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "false_rejection_rate": float((~own_result.accepted).mean()),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }

    for negative_type in (
        "mean_shift",
        "numeric_outliers",
        "unknown_categories",
    ):
        mask = negative_types == negative_type

        metrics[f"{negative_type}_detected"] = int(
            (~negative_result.accepted[mask]).sum()
        )

    return metrics, own_result, negative_result


def evaluate_label_flips(
    validator: FeatureSpaceValidator,
    X: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    sample_count: int = 20,
) -> tuple[int, int]:
    """Проверяет обнаружение намеренно изменённых целевых меток."""

    if sample_count <= 0 or sample_count > len(X):
        raise ValueError("Некорректное количество примеров")

    baseline = validator.validate(
        X=X,
        probabilities=probabilities,
    )

    eligible = np.flatnonzero(
        baseline.confidence >= validator.parameters.label_confidence_threshold
    )

    selected = eligible[:sample_count]

    if len(selected) < sample_count:
        raise ValueError("Недостаточно примеров с высокой уверенностью модели")

    flipped_labels = np.asarray(labels, dtype=np.int64).copy()
    flipped_labels[selected] = 1 - flipped_labels[selected]

    audited = validator.validate(
        X=X,
        probabilities=probabilities,
        labels=flipped_labels,
    )

    detected = int(audited.label_mismatch[selected].sum())

    if not np.array_equal(baseline.accepted, audited.accepted):
        raise RuntimeError("Аудит меток неожиданно изменил решения валидатора")

    if not np.allclose(
        baseline.rejection_score,
        audited.rejection_score,
    ):
        raise RuntimeError("Аудит меток неожиданно изменил rejection_score")

    return detected, sample_count


def save_validator_parameters(
    path: Path,
    feature_names: list[str],
    validators: dict[str, FeatureSpaceValidator],
    covariance_regularization: float,
    distance_quantile: float,
) -> str:
    """Сохраняет параметры валидаторов и возвращает SHA-256 архива."""

    arrays: dict[str, np.ndarray] = {
        "feature_names": np.asarray(feature_names, dtype=str),
        "covariance_regularization": np.asarray(
            covariance_regularization,
            dtype=np.float64,
        ),
        "distance_quantile": np.asarray(
            distance_quantile,
            dtype=np.float64,
        ),
    }

    for mode, validator in validators.items():
        if mode not in ("full", "streaming"):
            raise ValueError(f"Неизвестный режим: {mode}")

        parameters = validator.parameters
        prefix = mode

        arrays[f"{prefix}_mean"] = parameters.mean
        arrays[f"{prefix}_covariance"] = parameters.covariance
        arrays[f"{prefix}_regularized_covariance"] = parameters.regularized_covariance
        arrays[f"{prefix}_inverse_covariance"] = parameters.inverse_covariance
        arrays[f"{prefix}_distance_threshold"] = np.asarray(
            parameters.distance_threshold,
            dtype=np.float64,
        )
        arrays[f"{prefix}_confidence_threshold"] = np.asarray(
            parameters.confidence_threshold,
            dtype=np.float64,
        )
        arrays[f"{prefix}_label_confidence_threshold"] = np.asarray(
            parameters.label_confidence_threshold,
            dtype=np.float64,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)

    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_metrics(
    path: Path,
    results: dict[str, dict[str, float | int]],
) -> pd.DataFrame:
    """Сохраняет сравнительные метрики full и streaming в CSV."""

    required_modes = {"full", "streaming"}

    if set(results) != required_modes:
        raise ValueError("Для сохранения метрик необходимы режимы full и streaming")

    frame = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    frame.index.name = "mode"
    frame = frame.reset_index()

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")

    return frame


def save_negative_log(
    path: Path,
    results: dict[str, dict[str, float | int]],
    label_audits: dict[str, tuple[int, int]],
    statistics_comparison: dict[str, float | bool],
    max_false_rejection_rate: float,
) -> None:
    """Сохраняет результаты негативных контролей."""

    lines = [
        "LAB4 NEGATIVE CONTROL LOG",
        "=========================",
        "",
        "Synthetic negative samples: 60",
        "Mean shift: 20",
        "Numeric outliers: 20",
        "Unknown categories: 20",
        "",
    ]

    for mode in ("full", "streaming"):
        metrics = results[mode]
        detected = label_audits[mode]

        lines.extend(
            [
                f"[{mode.upper()}]",
                (
                    "Mean shift detected: "
                    f"{metrics['mean_shift_detected']}/20 "
                    f"{'PASS' if metrics['mean_shift_detected'] == 20 else 'FAIL'}"
                ),
                (
                    "Numeric outliers detected: "
                    f"{metrics['numeric_outliers_detected']}/20 "
                    f"{'PASS' if metrics['numeric_outliers_detected'] == 20 else 'FAIL'}"
                ),
                (
                    "Unknown categories detected: "
                    f"{metrics['unknown_categories_detected']}/20 "
                    f"{'PASS' if metrics['unknown_categories_detected'] == 20 else 'FAIL'}"
                ),
                (
                    "Foreign samples rejected: "
                    f"{metrics['rejected_foreign']}/60 "
                    f"{'PASS' if metrics['rejected_foreign'] == 60 else 'FAIL'}"
                ),
                (
                    "False rejection rate: "
                    f"{metrics['false_rejection_rate']:.4f} "
                    f"(limit={max_false_rejection_rate:.4f}) "
                    f"{'PASS' if metrics['false_rejection_rate'] <= max_false_rejection_rate else 'FAIL'}"
                ),
                (f"Label flips detected: {detected[0]}/{detected[1]} RECORDED"),
                "",
            ]
        )

    lines.extend(
        [
            "[FULL VS STREAMING STATISTICS]",
            (
                "Statistics within tolerance: "
                f"{statistics_comparison['within_tolerance']} "
                f"{'PASS' if statistics_comparison['within_tolerance'] else 'FAIL'}"
            ),
            (
                "Maximum mean difference: "
                f"{statistics_comparison['mean_max_abs_diff']:.12g}"
            ),
            (
                "Maximum covariance difference: "
                f"{statistics_comparison['covariance_max_abs_diff']:.12g}"
            ),
            "",
            "Label audit is separate from inference-time rejection.",
            "Negative samples are synthetic controlled examples.",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(config=None) -> None:
    """Запускает полный эксперимент ЛР 4."""

    # 1. Загрузка конфигурации и подготовка окружения.
    config = config or load_config()
    lab3_config = build_lab3_config(config)
    splits = load_split_indices(lab3_config)
    device = resolve_device(config.runtime.device)

    output_dir = PROJECT_ROOT / config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА 4")
    print("=" * 60)
    print(f"Variant: {config.variant}")
    print(f"Device: {device}")
    print(f"Train samples: {len(splits.train)}")
    print(f"Validation samples: {len(splits.validation)}")

    # 2. Подготовка данных и статистик.
    print("\n[1/7] Подготовка full и streaming режимов")

    full_bundle, full_statistics = prepare_full_mode(
        lab3_config,
        splits,
    )

    streaming_preprocessor, streaming_statistics = prepare_streaming_mode(
        lab3_config,
        splits,
    )

    statistics_comparison = compare_statistics(
        full_statistics,
        streaming_statistics,
        tolerance=1e-10,
    )

    if not statistics_comparison["within_tolerance"]:
        raise RuntimeError(
            "Статистики full и streaming не совпадают в пределах допуска"
        )

    # Проверяем одинаковый порядок признаков.
    full_feature_names = full_bundle.preprocessor.feature_names
    streaming_feature_names = streaming_preprocessor.feature_names

    if full_feature_names != streaming_feature_names:
        raise RuntimeError("Порядок признаков full и streaming не совпадает")

    feature_names = full_feature_names

    print("Full/streaming statistics: PASS")
    print(f"Mean max difference: {statistics_comparison['mean_max_abs_diff']:.12g}")
    print(
        "Covariance max difference: "
        f"{statistics_comparison['covariance_max_abs_diff']:.12g}"
    )

    # 3. Построение валидаторов.
    print("\n[2/7] Построение валидаторов")

    validators = {
        "full": fit_validator(
            mode="full",
            config=config,
            lab3_config=lab3_config,
            splits=splits,
            statistics=full_statistics,
            full_bundle=full_bundle,
        ),
        "streaming": fit_validator(
            mode="streaming",
            config=config,
            lab3_config=lab3_config,
            splits=splits,
            statistics=streaming_statistics,
            streaming_preprocessor=streaming_preprocessor,
        ),
    }

    # 4. Получение предсказаний MLP.
    print("\n[3/7] Получение предсказаний модели")

    _, full_probabilities = predict_validation(
        mode="full",
        config=lab3_config,
        lab4_config=config,
        splits=splits,
        device=device,
        full_bundle=full_bundle,
    )

    _, streaming_probabilities = predict_validation(
        mode="streaming",
        config=lab3_config,
        lab4_config=config,
        splits=splits,
        device=device,
        streaming_preprocessor=streaming_preprocessor,
    )

    probabilities_by_mode = {
        "full": full_probabilities,
        "streaming": streaming_probabilities,
    }

    # Подготовка validation-признаков в каждом режиме.
    validation_frame = load_raw_rows(
        lab3_config,
        splits.validation,
    )

    X_validation_by_mode = {
        "full": full_bundle.X_validation.astype(np.float64),
        "streaming": streaming_preprocessor.transform(validation_frame).astype(
            np.float64
        ),
    }

    preprocessors = {
        "full": full_bundle.preprocessor,
        "streaming": streaming_preprocessor,
    }

    # 5. Генерация негативных примеров и оценка.
    print("\n[4/7] Оценка валидаторов")

    results: dict[str, dict[str, float | int]] = {}
    label_audits: dict[str, tuple[int, int]] = {}

    for mode in config.data.loading_modes:
        print(f"\n--- {mode.upper()} ---")

        X_negative, invalid_negative, negative_types = create_negative_samples(
            config=lab3_config,
            splits=splits,
            preprocessor=preprocessors[mode],
        )

        # Получаем вероятности MLP непосредственно для синтетических примеров.
        probabilities_negative = predict_feature_matrix(
            X=X_negative,
            mode=mode,
            config=lab3_config,
            lab4_config=config,
            device=device,
        )

        if len(probabilities_negative) != len(X_negative):
            raise RuntimeError(
                "Количество вероятностей не совпадает "
                "с количеством синтетических примеров"
            )

        metrics, own_result, negative_result = evaluate_validator(
            validator=validators[mode],
            X_own=X_validation_by_mode[mode],
            probabilities_own=probabilities_by_mode[mode],
            X_negative=X_negative,
            probabilities_negative=probabilities_negative,
            invalid_negative=invalid_negative,
            negative_types=negative_types,
        )

        results[mode] = metrics

        label_audits[mode] = evaluate_label_flips(
            validator=validators[mode],
            X=X_validation_by_mode[mode],
            probabilities=probabilities_by_mode[mode],
            labels=splits.y_validation,
        )

        print(f"Own samples: {metrics['own_samples']}")
        print(f"Foreign samples: {metrics['foreign_samples']}")
        print(f"Rejected own: {metrics['rejected_own']}")
        print(f"Rejected foreign: {metrics['rejected_foreign']}")
        print(f"Rejection precision: {metrics['rejection_precision']:.4f}")
        print(f"Rejection recall: {metrics['rejection_recall']:.4f}")
        print(f"False rejection rate: {metrics['false_rejection_rate']:.4f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Label flips detected: {label_audits[mode][0]}/{label_audits[mode][1]}")

    # 6. Проверка обязательных критериев.
    print("\n[5/7] Проверка критериев")

    for mode, metrics in results.items():
        if metrics["false_rejection_rate"] > config.validator.max_false_rejection_rate:
            raise RuntimeError(f"{mode}: превышен допустимый false rejection rate")

        if metrics["rejected_foreign"] != 60:
            raise RuntimeError(f"{mode}: не все синтетические примеры отклонены")

        for negative_type in (
            "mean_shift",
            "numeric_outliers",
            "unknown_categories",
        ):
            if metrics[f"{negative_type}_detected"] != 20:
                raise RuntimeError(
                    f"{mode}: контроль {negative_type} пройден не полностью"
                )

        print(f"{mode}: PASS")

    print("All validation criteria: PASS")

    # 7. Сохранение артефактов.
    print("\n[6/7] Сохранение результатов")

    parameters_path = output_dir / "validator_params.npz"
    metrics_path = output_dir / "validator_metrics.csv"
    negative_log_path = output_dir / "validator_negative.log"
    run_info_path = output_dir / "run_info.json"

    parameters_hash = save_validator_parameters(
        path=parameters_path,
        feature_names=feature_names,
        validators=validators,
        covariance_regularization=(config.validator.covariance_regularization),
        distance_quantile=config.validator.distance_quantile,
    )

    save_metrics(
        path=metrics_path,
        results=results,
    )

    save_negative_log(
        path=negative_log_path,
        results=results,
        label_audits=label_audits,
        statistics_comparison=statistics_comparison,
        max_false_rejection_rate=(config.validator.max_false_rejection_rate),
    )

    # 8. Регистрация результатов в MLflow.
    run_ids: dict[str, str] = {}

    for mode in config.data.loading_modes:
        with mlflow.start_run(run_name=f"Lab4_{mode}_final") as run:
            mlflow.set_tags(
                {
                    "lab": "4",
                    "variant": config.variant,
                    "loading_mode": mode,
                    "profile": config.validator.profile,
                    "distance_method": config.validator.distance_method,
                }
            )

            mlflow.log_params(
                {
                    "variant": config.variant,
                    "loading_mode": mode,
                    "device": str(device),
                    "chunk_size": config.data.chunk_size,
                    "checkpoint": config.checkpoint_path,
                    "distance_method": config.validator.distance_method,
                    "covariance_regularization": (
                        config.validator.covariance_regularization
                    ),
                    "distance_quantile": (config.validator.distance_quantile),
                    "confidence_threshold": (config.validator.confidence_threshold),
                    "label_confidence_threshold": (
                        config.validator.label_confidence_threshold
                    ),
                    "max_false_rejection_rate": (
                        config.validator.max_false_rejection_rate
                    ),
                }
            )

            mlflow.log_metrics(
                {key: float(value) for key, value in results[mode].items()}
            )

            mlflow.log_metric(
                "label_flips_detected",
                float(label_audits[mode][0]),
            )

            run_ids[mode] = run.info.run_id

    run_info = {
        "lab_number": config.lab_number,
        "variant": config.variant,
        "device": str(device),
        "experiment_name": config.mlflow.experiment_name,
        "tracking_uri": config.mlflow.tracking_uri,
        "checkpoint": config.checkpoint_path,
        "loading_modes": config.data.loading_modes,
        "train_samples": len(splits.train),
        "validation_samples": len(splits.validation),
        "test_samples": len(splits.test),
        "feature_names": feature_names,
        "validator_parameters_sha256": parameters_hash,
        "statistics_comparison": statistics_comparison,
        "label_audits": {
            mode: {
                "detected": values[0],
                "total": values[1],
            }
            for mode, values in label_audits.items()
        },
        "mlflow_run_ids": run_ids,
        "results": results,
    }

    run_info_path.write_text(
        json.dumps(
            run_info,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    # Добавляем общие артефакты в оба запуска MLflow.
    for run_id in run_ids.values():
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(
                str(parameters_path),
                artifact_path="validator",
            )
            mlflow.log_artifact(
                str(metrics_path),
                artifact_path="evaluation",
            )
            mlflow.log_artifact(
                str(negative_log_path),
                artifact_path="evaluation",
            )
            mlflow.log_artifact(
                str(run_info_path),
                artifact_path="results",
            )

    print("\n[7/7] Эксперимент завершён")
    print("=" * 60)
    print(f"Parameters SHA-256: {parameters_hash}")
    print(f"Metrics: {metrics_path}")
    print(f"Negative log: {negative_log_path}")
    print(f"Run info: {run_info_path}")

    for mode, run_id in run_ids.items():
        print(f"MLflow {mode}: {run_id}")


if __name__ == "__main__":
    run_experiment()
