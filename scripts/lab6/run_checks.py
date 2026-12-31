import asyncio
import json
import subprocess
import time
from datetime import datetime, timezone

import httpx
import mlflow

from scripts.lab6.config import PROJECT_ROOT, load_config

CONFIG = load_config()
BASE_URL = f"http://{CONFIG.runtime.host}:{CONFIG.runtime.port}"
OUTPUT = PROJECT_ROOT / "reports" / "LAB6"
GOOD = {
    "Age": 29.0,
    "Fare": 26.0,
    "SibSp": 0,
    "Parch": 0,
    "Pclass": 2,
    "Sex": "female",
    "Embarked": "S",
}


def write_report(summary: dict) -> None:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = "недоступен"
    contracts = "\n".join(
        f"| {item['case']} | {item['expected_status']} | {item['actual_status']} | {'; '.join(error.get('msg', '') for error in item.get('explanation', [])) or '—'} | {'да' if item['passed'] else 'нет'} |"
        for item in summary["contract_cases"]
    )
    loads = "\n".join(
        f"| `{path}` | {item['requests']} | {item['errors']} | {item['mean_latency_ms']:.3f} |"
        for path, item in summary["endpoint_load"].items()
    )
    drill = summary["switch_drill"]
    report = f"""# Лабораторная работа № 6. FastAPI-сервис модели с бесшовным переключением

## Паспорт работы

- **Вариант:** {CONFIG.variant}.
- **Тема:** предоставление модели Titanic как сетевого сервиса FastAPI с валидацией входов и бесшовным переключением версий.
- **Дата выполнения:** {summary["timestamp_utc"][:10]}.
- **Автор:** Дорофеев Александр Сергеевич.
- **Коммит с основными результатами реализации:** [`{head[:7]}`](https://github.com/Fe1qqu/titanic-ml/commit/{head}).
- **Файл данных:** `{CONFIG.dataset_path}`.
- **Источник данных:** [dsindy/kaggle-titanic, data/train.csv](https://github.com/dsindy/kaggle-titanic/blob/master/data/train.csv).
- **URL загрузки:** `https://raw.githubusercontent.com/dsindy/kaggle-titanic/master/data/train.csv`.
- **SHA-256 файла данных:** `{CONFIG.dataset_sha256}`.
- **Связанный первоисточник:** [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data).
- **Лицензия:** отдельная лицензия в репозитории загрузки не указана; на странице соревнования Kaggle условия использования обозначены как `Subject to Competition Rules`.
- **Основные библиотеки:** FastAPI, Pydantic, PyTorch, NumPy, pandas, scikit-learn, Matplotlib, HTTPX, Uvicorn, MLflow.
- **Вычислительное устройство:** CPU для инференса сервиса; CUDA 12.6 доступна, но в этом прогоне не использовалась.
- **SHA-256 checkpoint модели:** `{CONFIG.checkpoint_sha256}`.
- **MLflow run ID:** `{summary.get("mlflow_run_id", "не записан")}`.

## Профиль и адреса

Сервис использует MLP из ЛР 3. На вход подаются `Age`, `Fare`, `SibSp`, `Parch`, `Pclass`, `Sex`, `Embarked`; целевая метка не требуется. Запросы со строковыми числами, отсутствующими полями, лишними полями, неподдерживаемыми категориями и выходом за диапазоны отклоняются с HTTP 422 и описанием ошибки.

Реестр фиксирует статусы `готовится`, `пробная`, `рабочая` и `снята`; переходы сопровождаются временем и причиной в `registry.json`.

| Адрес | Метод | Назначение и схема |
|---|---|---|
| `/health` | GET | Готовность и активная версия |
| `/predict` | POST | Признаки Titanic; ответ: вероятность выживания, класс и версия |
| `/metrics` | GET | Число успешных и ошибочных предсказаний, доля успеха, p95 задержки |
| `/models` | GET | Версии, статус, SHA-256, метрики и история статусов |
| `/models` | POST | Регистрация версии; файл проверяется по SHA-256 до загрузки |
| `/promote` | POST | Продвижение `{{"version_id": "v2"}}` на 100% трафика |
| `/rollback` | POST | Атомарный возврат на `{{"version_id": "v1"}}` |

## Контрактные проверки

Прогон: `scripts/lab6/run_checks.py`, MLflow run `{summary.get("mlflow_run_id", "не записан")}`.

| Случай | Ожидался код | Фактический код | Объяснение отказа | Пройден |
|---|---:|---:|---|---|
{contracts}
| hash_mismatch | 409 | {409 if summary["hash_mismatch_rejected"] else "ошибка"} | {"да" if summary["hash_mismatch_rejected"] else "нет"} |

## Короткая нагрузка

Каждый адрес проверен {CONFIG.runtime.load_requests_per_endpoint} параллельными запросами. Данные и средняя задержка получены скриптом `scripts/lab6/run_checks.py` и сохранены в `service_tests.log`.

| Адрес | Запросы | Ошибки | Средняя задержка, мс |
|---|---:|---:|---:|
{loads}

## Дрилл переключения и отката

Под нагрузкой из {drill["requests"]} предсказаний выполнено продвижение `v2` на полную долю и откат на `v1`. Успешные запросы: {drill["requests"] - drill["errors"]}; ошибки: {drill["errors"]}; доля успеха: {drill["success_rate"]:.6f}; наблюдались версии: {", ".join(drill["versions_seen"])}. Эти значения получены в `scripts/lab6/run_checks.py`, MLflow run `{summary.get("mlflow_run_id", "не записан")}`. Любой ошибочный ответ считается потерянным запросом.

История переходов и отпечатки версий находятся в `registry.json`; подробные ответы и задержки — в `drill.json` и `service_tests.log`.
Тексты объяснений 422 сохранены в `drill.json` в `contract_cases[].explanation`.

Примечание о воспроизводимости: `.gitattributes` задаёт для CSV `eol=lf`; перед сверкой с манифестом сервис нормализует окончания строк в CRLF. Поэтому проверяется тот же канонический хеш, что указан в паспорте и `data/hash_manifest.json`.

## Мониторинг

Отдельный процесс `python -m scripts.lab6.monitor` опрашивает API сервиса, записывает текстовые снимки в `monitor.jsonl` и обновляет график `monitor_metrics.png`. Сам сервис мониторинга предоставляет `/health`, `/state` и `/plot.png` на порту 8001.

## Выводы

Сервис загружает две версии модели из checkpoint ЛР 3. Модель и предобработчик хранятся как неизменяемый снимок; переключение выполняется заменой активного указателя под блокировкой, поэтому уже начатый запрос завершается на прежней версии. При запуске данного прогона подтверждены результаты в таблицах выше.
"""
    (OUTPUT / "lab6_report.md").write_text(report, encoding="utf-8")


async def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_lines = []
    contract_results = []
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        cases = [
            ("valid", GOOD, 200),
            (
                "missing_field",
                {key: value for key, value in GOOD.items() if key != "Age"},
                422,
            ),
            ("wrong_type", {**GOOD, "Pclass": "2"}, 422),
            ("outside_range", {**GOOD, "Age": 101}, 422),
        ]
        for name, body, expected in cases:
            response = await client.post("/predict", json=body)
            record = {
                "case": name,
                "expected_status": expected,
                "actual_status": response.status_code,
                "passed": response.status_code == expected,
            }
            if response.status_code == 422:
                record["explanation"] = response.json().get("detail")
                detail_text = "; ".join(
                    f"{'.'.join(str(part) for part in error.get('loc', []))}: {error.get('msg', '')}"
                    for error in record["explanation"]
                )
                log_lines.append(f"CONTRACT_DETAIL {name}: {detail_text}")
            contract_results.append(record)
            log_lines.append(
                f"CONTRACT {name}: expected={expected} actual={response.status_code} passed={record['passed']}"
            )
            if not record["passed"]:
                raise AssertionError(
                    f"Контрактный случай {name} завершился кодом {response.status_code}"
                )

        bad_registration = {
            "version_id": "v999",
            "path": CONFIG.checkpoint_path,
            "sha256": "0" * 64,
            "model_key": "full",
            "metrics": {"accuracy": 0.0},
        }
        mismatch_response = await client.post("/models", json=bad_registration)
        if mismatch_response.status_code != 409:
            raise AssertionError(
                f"Негативный контроль хеша: ожидался 409, получен {mismatch_response.status_code}"
            )
        log_lines.append("NEGATIVE hash_mismatch: expected=409 actual=409 passed=True")

        n = CONFIG.runtime.load_requests_per_endpoint

        async def send(job):
            path, method, body = job
            start = time.perf_counter()
            response = await client.request(method, path, json=body)
            return {
                "path": path,
                "status": response.status_code,
                "latency_ms": (time.perf_counter() - start) * 1000,
            }

        endpoint_summary = {}
        load_specs = [
            ("/health", "GET", None),
            ("/predict", "POST", GOOD),
            ("/metrics", "GET", None),
            ("/models", "GET", None),
            ("/promote", "POST", {"version_id": "v2"}),
            ("/rollback", "POST", {"version_id": "v1"}),
        ]
        for spec in load_specs:
            subset = await asyncio.gather(*(send(spec) for _ in range(n)))
            errors = sum(
                item["status"] < 200 or item["status"] >= 300 for item in subset
            )
            endpoint_summary[spec[0]] = {
                "requests": len(subset),
                "errors": errors,
                "mean_latency_ms": sum(item["latency_ms"] for item in subset)
                / len(subset),
            }
            log_lines.append(
                f"LOAD {spec[0]}: requests={len(subset)} errors={errors} mean_latency_ms={endpoint_summary[spec[0]]['mean_latency_ms']:.3f}"
            )
            if errors:
                raise AssertionError(f"Ошибки нагрузки на {spec[0]}: {errors}")

        drill_start = (await client.get("/metrics")).json()
        drill_requests = 0
        drill_errors = 0
        drill_versions = set()
        for batch in range(10):
            pending = [client.post("/predict", json=GOOD) for _ in range(100)]
            action_index = None
            if batch == 4:
                action_index = len(pending)
                pending.append(client.post("/promote", json={"version_id": "v2"}))
            elif batch == 5:
                action_index = len(pending)
                pending.append(client.post("/rollback", json={"version_id": "v1"}))
            batch_results = await asyncio.gather(*pending)
            responses = batch_results[:100]
            drill_requests += len(responses)
            drill_errors += sum(response.status_code != 200 for response in responses)
            drill_versions.update(
                response.json()["version_id"]
                for response in responses
                if response.status_code == 200
            )
            if batch == 4:
                promoted = batch_results[action_index]
                if (
                    promoted.status_code != 200
                    or promoted.json()["traffic_share"] != 1.0
                ):
                    raise AssertionError(
                        "Продвижение пробной версии не завершилось на 100%"
                    )
            if batch == 5:
                rolled_back = batch_results[action_index]
                if (
                    rolled_back.status_code != 200
                    or rolled_back.json()["active_version"] != "v1"
                ):
                    raise AssertionError("Откат не вернул v1")
        drill_end = (await client.get("/metrics")).json()
        if drill_errors:
            raise AssertionError(
                f"Во время переключения потеряно/ошибочно обработано запросов: {drill_errors}"
            )
        if not {"v1", "v2"}.issubset(drill_versions):
            raise AssertionError(
                f"Во время дрилла не наблюдались обе версии: {drill_versions}"
            )

        models = (await client.get("/models")).json()
        required_statuses = {"готовится", "пробная", "рабочая", "снята"}
        observed_statuses = {
            history_item["status"]
            for version in models["versions"]
            for history_item in version["history"]
        }
        missing_statuses = required_statuses - observed_statuses
        if missing_statuses:
            raise AssertionError(
                f"В истории реестра отсутствуют статусы: {sorted(missing_statuses)}"
            )
        log_lines.append(
            f"REGISTRY statuses={','.join(sorted(observed_statuses))} passed=True"
        )
        final_registry = {
            "variant": CONFIG.variant,
            "active_version": models["active_version"],
            "versions": models["versions"],
        }
        (OUTPUT / "registry.json").write_text(
            json.dumps(final_registry, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "variant": CONFIG.variant,
            "contract_cases": contract_results,
            "endpoint_load": endpoint_summary,
            "switch_drill": {
                "requests": drill_requests,
                "errors": drill_errors,
                "success_rate": (drill_requests - drill_errors) / drill_requests,
                "versions_seen": sorted(drill_versions),
                "metrics_before": drill_start,
                "metrics_after": drill_end,
            },
            "hash_mismatch_rejected": mismatch_response.status_code == 409,
        }
        (OUTPUT / "drill.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        log_lines.append(
            f"DRILL requests={drill_requests} errors={drill_errors} success_rate={summary['switch_drill']['success_rate']:.6f} versions={','.join(sorted(drill_versions))}"
        )

    log_lines.append("RESULT PASS")
    log_path = OUTPUT / "service_tests.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    mlflow.set_tracking_uri(CONFIG.mlflow.tracking_uri)
    mlflow.set_experiment(CONFIG.mlflow.experiment_name)
    with mlflow.start_run(run_name="lab6_contract_load_and_switch_drill") as run:
        mlflow.log_param("variant", CONFIG.variant)
        mlflow.log_param(
            "requests_per_endpoint", CONFIG.runtime.load_requests_per_endpoint
        )
        mlflow.log_param("checkpoint_sha256", CONFIG.checkpoint_sha256)
        mlflow.log_metric("drill_requests", drill_requests)
        mlflow.log_metric("drill_errors", drill_errors)
        mlflow.log_metric("drill_success_rate", summary["switch_drill"]["success_rate"])
        for path, row in endpoint_summary.items():
            mlflow.log_metric(
                f"errors_{path.strip('/').replace('/', '_')}", row["errors"]
            )
        mlflow.log_artifact(str(log_path))
        mlflow.log_artifact(str(OUTPUT / "drill.json"))
        mlflow.log_artifact(str(OUTPUT / "registry.json"))
        summary["mlflow_run_id"] = run.info.run_id
        (OUTPUT / "drill.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    write_report(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
