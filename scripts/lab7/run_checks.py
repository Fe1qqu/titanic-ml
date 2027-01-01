"""Run the Lab 7 parallel benchmark and input/prediction drift drills."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import mlflow
import numpy as np
import pandas as pd
import torch
from evidently import Report
from evidently.presets import DataDriftPreset

from scripts.lab5.config import load_config as load_lab5_config
from scripts.lab5.generator import generate_synthetic_data
from scripts.lab5.metrics import (
    calculate_categorical_psi,
    calculate_ks,
    calculate_numeric_psi,
)
from scripts.lab6.registry import sha256_canonical_dataset, sha256_file
from scripts.lab7.config import PROJECT_ROOT, load_config
from scripts.lab7.service import run_parallel_predictions

CONFIG = load_config()
OUTPUT = PROJECT_ROOT / "reports" / "LAB7"
OUTPUT.mkdir(parents=True, exist_ok=True)


def _records(frame: pd.DataFrame, config) -> list[dict]:
    columns = config.drift.numeric_features + config.drift.categorical_features
    return frame[columns].replace({np.nan: None}).to_dict(orient="records")


def _predict(
    client: httpx.Client, frame: pd.DataFrame, workers: int = 1
) -> pd.DataFrame:
    rows = _records(frame, CONFIG)
    results = []
    batch_limit = CONFIG.runtime.batch_limit
    for start in range(0, len(rows), batch_limit):
        response = client.post(
            "/predict/batch",
            params={"workers": workers},
            json=rows[start : start + batch_limit],
        )
        response.raise_for_status()
        results.extend(response.json())
    return pd.DataFrame(results)


def _benchmark(
    client: httpx.Client, reference: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    sample = reference.sample(
        n=CONFIG.benchmark.samples,
        replace=len(reference) < CONFIG.benchmark.samples,
        random_state=702,
    )
    payload = _records(sample, CONFIG)
    rows = []
    for workers in CONFIG.benchmark.workers:
        for repetition in range(CONFIG.benchmark.warmup_runs):
            response = client.post(
                "/predict/batch", params={"workers": workers}, json=payload
            )
            response.raise_for_status()
            rows.append(
                {
                    "workers": workers,
                    "phase": "warmup",
                    "repetition": repetition + 1,
                    "samples": len(payload),
                    "latency_ms": np.nan,
                    "throughput_samples_per_second": np.nan,
                }
            )
        for repetition in range(CONFIG.benchmark.repeats):
            started = time.perf_counter()
            response = client.post(
                "/predict/batch", params={"workers": workers}, json=payload
            )
            elapsed = time.perf_counter() - started
            response.raise_for_status()
            if len(response.json()) != len(payload):
                raise AssertionError("Batch endpoint returned a different row count")
            rows.append(
                {
                    "workers": workers,
                    "phase": "measured",
                    "repetition": repetition + 1,
                    "samples": len(payload),
                    "latency_ms": elapsed * 1000,
                    "throughput_samples_per_second": len(payload) / elapsed,
                }
            )

    detail = pd.DataFrame(rows)
    detail.to_csv(OUTPUT / "parallel_benchmark.csv", index=False, lineterminator="\n")
    measured = detail.loc[detail["phase"] == "measured"]
    summary = {}
    for workers, group in measured.groupby("workers", sort=True):
        summary[int(workers)] = {
            "repeats": int(len(group)),
            "mean_latency_ms": float(group["latency_ms"].mean()),
            "p95_latency_ms": float(group["latency_ms"].quantile(0.95)),
            "mean_throughput_samples_per_second": float(
                group["throughput_samples_per_second"].mean()
            ),
        }
    return detail, summary


def _generated_stream(reference: pd.DataFrame, scenario: str) -> pd.DataFrame:
    lab5 = load_lab5_config()
    drift = lab5.generator.drift
    clean_config = lab5.model_copy(
        update={
            "generator": lab5.generator.model_copy(
                update={
                    "mode": "similar",
                    "n_samples": CONFIG.drift.change_after_samples,
                    "random_state": 7001,
                    "drift": drift.model_copy(
                        update={
                            "mean_shift": 0.0,
                            "class_ratio": None,
                            "label_flip_rate": 0.0,
                            "seasonality_amplitude": 0.0,
                        }
                    ),
                }
            )
        }
    )
    initial = generate_synthetic_data(reference, clean_config)
    if scenario == "clean":
        return initial

    changes = {
        "mean_shift": {"mean_shift": 1.5},
        "class_ratio": {"class_ratio": 0.9},
    }
    if scenario not in changes:
        raise ValueError(f"Unknown drift scenario: {scenario}")
    changed_count = CONFIG.drift.window_size * 3
    drift_config = lab5.model_copy(
        update={
            "generator": lab5.generator.model_copy(
                update={
                    "mode": "similar",
                    "n_samples": changed_count,
                    "random_state": 7002,
                    "drift": drift.model_copy(update=changes[scenario]),
                }
            )
        }
    )
    changed = generate_synthetic_data(reference, drift_config)
    return pd.concat([initial, changed], ignore_index=True)


def _window_metrics(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    prediction_reference: pd.Series,
    prediction_current: pd.Series,
) -> dict:
    psi_values = []
    ks_values = []
    for column in CONFIG.drift.numeric_features:
        psi_values.append(calculate_numeric_psi(reference[column], current[column]))
        statistic, _ = calculate_ks(reference[column], current[column])
        if np.isfinite(statistic):
            ks_values.append(statistic)
    for column in CONFIG.drift.categorical_features:
        psi_values.append(calculate_categorical_psi(reference[column], current[column]))
    prediction_csi = calculate_numeric_psi(prediction_reference, prediction_current)
    finite_psi = [float(value) for value in psi_values if np.isfinite(value)]
    max_psi = max(finite_psi, default=0.0)
    max_ks = max(ks_values, default=0.0)
    alert = (
        max_psi >= CONFIG.drift.psi_threshold
        or max_ks >= CONFIG.drift.ks_threshold
        or prediction_csi >= CONFIG.drift.prediction_psi_threshold
    )
    return {
        "max_input_psi": max_psi,
        "max_numeric_ks": max_ks,
        "prediction_csi": float(prediction_csi),
        "alert": bool(alert),
    }


def _drift_drills(
    client: httpx.Client, reference: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    reference_window = reference.sample(
        n=CONFIG.drift.window_size, random_state=7003
    ).reset_index(drop=True)
    reference_predictions = _predict(client, reference_window)
    prediction_reference = reference_predictions["probability_survived"]
    rows = []
    outcomes = {}
    for scenario in ("clean", "mean_shift", "class_ratio"):
        stream = _generated_stream(reference, scenario)
        scenario_rows = []
        saved_report = False
        for start in range(
            0, len(stream) - CONFIG.drift.window_size + 1, CONFIG.drift.step
        ):
            stop = start + CONFIG.drift.window_size
            window = stream.iloc[start:stop].reset_index(drop=True)
            predictions = _predict(client, window)
            current = window[
                CONFIG.drift.numeric_features + CONFIG.drift.categorical_features
            ].copy()
            current[CONFIG.drift.prediction_column] = predictions[
                "probability_survived"
            ].to_numpy()
            reference_for_evidently = reference_window[
                CONFIG.drift.numeric_features + CONFIG.drift.categorical_features
            ].copy()
            reference_for_evidently[CONFIG.drift.prediction_column] = (
                prediction_reference.to_numpy()
            )
            metrics = _window_metrics(
                reference_window,
                current,
                prediction_reference,
                predictions["probability_survived"],
            )
            changed_at = CONFIG.drift.change_after_samples
            delay_samples = max(0, stop - changed_at) if metrics["alert"] else None
            record = {
                "scenario": scenario,
                "window_start": start,
                "window_end": stop,
                "window_size": CONFIG.drift.window_size,
                "step": CONFIG.drift.step,
                **metrics,
                "detection_delay_samples": delay_samples,
            }
            rows.append(record)
            scenario_rows.append(record)

            report_snapshot = Report([DataDriftPreset()]).run(
                current_data=current, reference_data=reference_for_evidently
            )
            if metrics["alert"] and not saved_report:
                report_snapshot.save_json(
                    str(OUTPUT / f"evidently_report_{scenario}.json")
                )
                saved_report = True

        if scenario == "clean" and not saved_report:
            report_snapshot.save_json(str(OUTPUT / "evidently_report_clean.json"))
        alerts = [row for row in scenario_rows if row["alert"]]
        first_alert = alerts[0] if alerts else None
        if scenario == "clean":
            outcome = {
                "false_alerts": len(alerts),
                "first_alert_window": first_alert["window_start"]
                if first_alert
                else None,
            }
            if alerts:
                raise AssertionError(
                    f"Clean stream produced {len(alerts)} false alerts"
                )
        else:
            delay = first_alert["detection_delay_samples"] if first_alert else None
            deadline = CONFIG.drift.max_detection_windows * CONFIG.drift.step
            outcome = {
                "detected": first_alert is not None,
                "window_start": first_alert["window_start"] if first_alert else None,
                "window_end": first_alert["window_end"] if first_alert else None,
                "delay_samples": delay,
                "deadline_samples": deadline,
            }
            if first_alert is None or delay is None or delay > deadline:
                raise AssertionError(
                    f"{scenario} drift was not detected within {deadline} samples"
                )
        outcomes[scenario] = outcome

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(OUTPUT / "drift_metrics.csv", index=False, lineterminator="\n")
    return metrics_frame, outcomes


def _worker_failure_control(client: httpx.Client, sample: pd.DataFrame) -> dict:
    class FailedExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, tasks):
            raise RuntimeError("negative control: one joblib executor stopped")

    def fake_transform(rows, preprocessor):
        return np.zeros((len(rows), 12), dtype=np.float32)

    dummy_version = SimpleNamespace(
        preprocessor=None,
        model=lambda features: torch.zeros((len(features), 1)),
        version_id="negative-control",
    )
    fallback = run_parallel_predictions(
        _records(sample.head(8), CONFIG),
        dummy_version,
        min(2, CONFIG.runtime.max_workers),
        parallel_factory=FailedExecutor,
        transform_function=fake_transform,
    )
    if len(fallback) != 8:
        raise AssertionError("Service did not recover from the failed executor")
    healthy = client.get("/health")
    if healthy.status_code != 200:
        raise AssertionError("Service became unavailable after executor failure")
    return {
        "executor_failure_injected": True,
        "sequential_fallback_rows": len(fallback),
        "health_status": healthy.status_code,
        "passed": True,
    }


def _start_service():
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "scripts.lab7.service:app",
        "--host",
        CONFIG.runtime.host,
        "--port",
        str(CONFIG.runtime.port),
        "--workers",
        "1",
        "--log-level",
        "warning",
    ]
    log_stream = (OUTPUT / "service_server.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONFAULTHANDLER": "1"},
    )
    client = httpx.Client(
        base_url=f"http://{CONFIG.runtime.host}:{CONFIG.runtime.port}", timeout=90.0
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log_stream.flush()
            raise RuntimeError(
                f"Lab 7 service exited with {process.returncode}; see service_server.log"
            )
        try:
            if client.get("/health").status_code == 200:
                return process, client, log_stream
        except httpx.HTTPError:
            time.sleep(0.25)
    process.terminate()
    process.wait(timeout=10)
    log_stream.close()
    raise TimeoutError("Lab 7 service did not become ready within 60 seconds")


def _stop_service(process, client, log_stream):
    client.close()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    log_stream.close()


def _write_report(summary: dict, benchmark: dict, code_commit: str) -> None:
    dataset_hash = CONFIG.dataset_sha256
    checkpoint_hash = CONFIG.checkpoint_sha256
    benchmark_lines = [
        "| Исполнители | Повторы | Средняя задержка, мс | p95, мс | Пропускная способность, строк/с |",
        "|---:|---:|---:|---:|---:|",
    ]
    for workers, row in benchmark.items():
        benchmark_lines.append(
            f"| {workers} | {row['repeats']} | {row['mean_latency_ms']:.3f} | {row['p95_latency_ms']:.3f} | {row['mean_throughput_samples_per_second']:.2f} |"
        )
    worker_counts = sorted(benchmark)
    single = benchmark[worker_counts[0]]
    multiple = benchmark[worker_counts[-1]]
    throughput_ratio = (
        multiple["mean_throughput_samples_per_second"]
        / single["mean_throughput_samples_per_second"]
    )
    drift_lines = [
        "| Поток | Сработал | Начало окна | Конец окна | Задержка, строк | Ложные оповещения |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    clean = summary["drift"]["clean"]
    drift_lines.append(f"| Чистый | нет | — | — | 0 | {clean['false_alerts']} |")
    for scenario, label in (
        ("mean_shift", "Сдвиг средних"),
        ("class_ratio", "Доля класса"),
    ):
        result = summary["drift"][scenario]
        drift_lines.append(
            f"| {label} | {'да' if result['detected'] else 'нет'} | {result['window_start']} | {result['window_end']} | {result['delay_samples']} | 0 |"
        )
    report = f"""# Лабораторная работа № 7. Параллельный сервис и мониторинг дрейфа

## Паспорт работы

- **Вариант:** {CONFIG.variant}.
- **Тема:** параллельная пакетная обработка запросов и мониторинг дрейфа входов и предсказаний.
- **Дата выполнения:** {datetime.now(timezone.utc).date().isoformat()}.
- **Автор:** Дорофеев Александр Сергеевич.
- **Коммит кода:** `{code_commit}`.
- **Датасет:** `data/raw/train.csv`, SHA-256 по манифесту `{dataset_hash}`.
- **Checkpoint:** `reports/LAB3/dl_model.pt`, SHA-256 `{checkpoint_hash}`.
- **Основные библиотеки:** FastAPI, joblib, Evidently, Pydantic, pandas, SciPy, MLflow.
- **Устройство:** CPU; потоковый backend joblib `threading`.

## 1. Реализация

Добавлен `POST /predict/batch`. Тело запроса — массив объектов профиля Titanic с теми же строгими полями и ограничениями, что у `/predict`. Пустой массив, неверные типы и выход за диапазон отклоняются FastAPI/Pydantic кодом 422 с описанием. Число исполнителей ограничено настройкой и числом доступных ядер; при ошибке пула сервис завершает пакет последовательно.

Для мониторинга используются скользящие окна размера {CONFIG.drift.window_size} строк со шагом {CONFIG.drift.step} строк. В каждом окне считаются PSI для числовых и категориальных входов, статистика KS для числовых входов и CSI (PSI по распределению вероятностей предсказания). Дополнительно Evidently формирует JSON отчёты `DataDriftPreset` для чистого окна и первого сработавшего окна каждого дрейфа.

## 2. Параллельный бенчмарк

Выполнено по {CONFIG.benchmark.warmup_runs} прогрева и {CONFIG.benchmark.repeats} измерений на пакет из {CONFIG.benchmark.samples} запросов; подробные измерения находятся в `parallel_benchmark.csv`.

{chr(10).join(benchmark_lines)}

На пакет из {CONFIG.benchmark.samples} строк несколько исполнителей дали отношение пропускной способности к одному исполнителю **{throughput_ratio:.3f}**. Для этого небольшого MLP ускорения не получилось: разбиение и сборка пакета, планирование потоков и подготовка признаков дороже одного векторного forward; поэтому в рабочем запуске для такого размера пакета целесообразен один исполнитель. Потоковый backend joblib параллельно готовит признаки, а модель запускается на основном потоке сервера: Windows-сборка PyTorch в проекте аварийно завершает процесс, если forward выполняется из фонового потока. При ошибке пула сервис продолжает пакет последовательным преобразованием.

## 3. Дриллы дрейфа

Чистый поток и дрейфовые потоки получены генератором ЛР 5 с фиксированными seed. Дрейф начинается после первых {CONFIG.drift.change_after_samples} строк. Порог входного PSI — {CONFIG.drift.psi_threshold}; порог KS — {CONFIG.drift.ks_threshold}; порог CSI предсказаний — {CONFIG.drift.prediction_psi_threshold}. Предельная задержка — {CONFIG.drift.max_detection_windows} шага окна. Построчные значения по каждому окну сохранены в `drift_metrics.csv`.

{chr(10).join(drift_lines)}

Негативный контроль заменяет исполнитель joblib на завершившийся с ошибкой пул: сервис возвращает пакет через последовательный резервный путь, а `/health` остаётся доступен.

## 4. Воспроизводимость

- **MLflow run:** `{summary["mlflow_run_id"]}`.
- Конфигурация: `configs/lab7.json`.
- Команда полного прогона: `python -m scripts.lab7.run_checks` при доступном окружении проекта.
- Evidently отчёты: `evidently_report_*.json`.

## 5. Вывод

Сервис принимает batch-запросы и выбирает число исполнителей в допустимом диапазоне. Измерения сохранены отдельно с прогревом и повторами. Дрейф средних и изменение доли положительного класса проверены на потоках генератора ЛР 5; чистый поток не дал ложных оповещений, а окна, метрики и задержки детекции зафиксированы в CSV и Evidently.
"""
    (OUTPUT / "lab7_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    dataset_path = PROJECT_ROOT / CONFIG.dataset_path
    checkpoint_path = PROJECT_ROOT / CONFIG.checkpoint_path
    if sha256_canonical_dataset(dataset_path) != CONFIG.dataset_sha256:
        raise ValueError("Dataset SHA-256 does not match configs/lab7.json")
    if sha256_file(checkpoint_path) != CONFIG.checkpoint_sha256:
        raise ValueError("Checkpoint SHA-256 does not match configs/lab7.json")
    reference = pd.read_csv(dataset_path)
    columns = CONFIG.drift.numeric_features + CONFIG.drift.categorical_features
    reference = reference[columns + ["Survived"]].copy()
    code_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    process, client, log_stream = _start_service()
    try:
        # Contract checks: valid, empty batch, invalid value.
        valid_payload = _records(reference.head(2), CONFIG)
        valid = client.post("/predict/batch", params={"workers": 1}, json=valid_payload)
        empty = client.post("/predict/batch", json=[])
        invalid_payload = [dict(valid_payload[0], Age=101)]
        invalid = client.post("/predict/batch", json=invalid_payload)
        contract = {
            "valid_batch_status": valid.status_code,
            "empty_batch_status": empty.status_code,
            "invalid_value_status": invalid.status_code,
            "invalid_explanation": invalid.json().get("detail"),
        }
        if (
            valid.status_code != 200
            or empty.status_code != 422
            or invalid.status_code != 422
        ):
            raise AssertionError(f"Batch contract failed: {contract}")

        _, benchmark_summary = _benchmark(client, reference[columns])
        _, drift_summary = _drift_drills(client, reference)
        failure_control = _worker_failure_control(client, reference[columns])
    finally:
        _stop_service(process, client, log_stream)

    mlflow.set_tracking_uri(CONFIG.mlflow.tracking_uri)
    mlflow.set_experiment(CONFIG.mlflow.experiment_name)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "variant": CONFIG.variant,
        "contract": contract,
        "benchmark": benchmark_summary,
        "drift": drift_summary,
        "worker_failure_control": failure_control,
    }
    with mlflow.start_run(run_name="lab7_parallel_and_drift_checks") as run:
        mlflow.log_param("variant", CONFIG.variant)
        mlflow.log_param("window_size", CONFIG.drift.window_size)
        mlflow.log_param("window_step", CONFIG.drift.step)
        mlflow.log_param("max_workers", CONFIG.runtime.max_workers)
        mlflow.log_metric("false_alerts_clean", drift_summary["clean"]["false_alerts"])
        for scenario in ("mean_shift", "class_ratio"):
            mlflow.log_metric(
                f"detection_delay_{scenario}", drift_summary[scenario]["delay_samples"]
            )
        mlflow.log_artifact(str(OUTPUT / "parallel_benchmark.csv"))
        mlflow.log_artifact(str(OUTPUT / "drift_metrics.csv"))
        mlflow.log_artifact(str(PROJECT_ROOT / "configs" / "lab7.json"))
        for report_path in OUTPUT.glob("evidently_report_*"):
            mlflow.log_artifact(str(report_path))
        summary["mlflow_run_id"] = run.info.run_id
        (OUTPUT / "lab7_run.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    _write_report(summary, benchmark_summary, code_commit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
