import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from scripts.lab3.config import load_config as load_lab3_config
from scripts.lab3.data import TabularPreprocessor, load_split_indices
from scripts.lab3.model import TitanicMLP
from scripts.lab6.config import Lab6Config, PROJECT_ROOT

VALID_STATUSES = {"готовится", "пробная", "рабочая", "снята"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_canonical_dataset(path: Path) -> str:
    """Hash CSV content with CRLF line endings, as recorded in the manifest."""
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(content).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class LoadedVersion:
    version_id: str
    path: Path
    sha256: str
    model_key: str
    model: TitanicMLP
    preprocessor: TabularPreprocessor
    metrics: dict[str, float]


class ModelRegistry:
    """Immutable model snapshots behind a lock-protected active pointer."""

    def __init__(self, config: Lab6Config, output_path: Path):
        self.config = config
        self.output_path = output_path
        self._lock = threading.RLock()
        self._versions: dict[str, LoadedVersion] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._active_id = "v1"
        self._previous_id: str | None = None
        dataset_path = PROJECT_ROOT / config.dataset_path
        if sha256_canonical_dataset(dataset_path) != config.dataset_sha256:
            raise ValueError("SHA-256 датасета не совпадает с configs/lab6.json")
        self._preprocessor = self._fit_preprocessor()
        self._load_initial_versions()

    def _fit_preprocessor(self) -> TabularPreprocessor:
        lab3 = load_lab3_config()
        splits = load_split_indices(lab3)
        frame_path = PROJECT_ROOT / lab3.dataset_path
        import pandas as pd

        frame = pd.read_csv(
            frame_path,
            usecols=lab3.numeric_features + lab3.categorical_features,
        )
        processor = TabularPreprocessor(
            lab3.numeric_features, lab3.categorical_features
        )
        return processor.fit(frame.iloc[splits.train])

    def _load_model(
        self,
        version_id: str,
        path: Path,
        sha256: str,
        model_key: str,
        metrics: dict[str, float],
    ) -> LoadedVersion:
        if not path.is_file():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        actual_hash = sha256_file(path)
        if actual_hash != sha256:
            raise ValueError(f"SHA-256 модели {version_id} не совпадает с заявленным")
        if model_key not in {"full", "streaming"}:
            raise ValueError("model_key должен быть full или streaming")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        info = checkpoint[model_key]
        model = TitanicMLP(info["input_dim"], self._lab3_model_config())
        model.load_state_dict(info["state_dict"])
        model.eval()
        return LoadedVersion(
            version_id, path, sha256, model_key, model, self._preprocessor, metrics
        )

    def _lab3_model_config(self):
        from scripts.lab3.config import load_config as load_lab3_config

        return load_lab3_config().model

    def _load_initial_versions(self) -> None:
        if self.output_path.is_file():
            previous = json.loads(self.output_path.read_text(encoding="utf-8"))
            if previous.get("variant") != self.config.variant:
                raise ValueError("В registry.json записан другой вариант")
            active = previous.get("active_version")
            records = previous.get("versions", [])
            if active not in {record.get("version") for record in records}:
                raise ValueError("registry.json не содержит активную версию")
            if not {"v1", "v2"}.issubset({record.get("version") for record in records}):
                raise ValueError("registry.json не содержит две стартовые версии")
            self._active_id = active
            to_restore: list[tuple[str, str]] = []
            for record in previous.get("versions", []):
                version_id = record["version"]
                restored_status = record["status"]
                self._records[version_id] = record
                self._transition(
                    version_id, "готовится", "Перезапуск: загрузка и проверка версии"
                )
                version_path = (PROJECT_ROOT / record["path"]).resolve()
                allowed = (PROJECT_ROOT / "reports" / "LAB3").resolve()
                if allowed not in version_path.parents:
                    raise ValueError(
                        f"Путь версии {version_id} находится вне reports/LAB3"
                    )
                self._versions[version_id] = self._load_model(
                    version_id,
                    version_path,
                    record["sha256"],
                    record["model_key"],
                    record["metrics"],
                )
                to_restore.append((version_id, restored_status))
            for version_id, restored_status in to_restore:
                self._transition(
                    version_id,
                    restored_status,
                    "Загрузка версии завершена; прежний статус восстановлен",
                )
            self._save()
            return

        path = PROJECT_ROOT / self.config.checkpoint_path
        digest = sha256_file(path)
        if digest != self.config.checkpoint_sha256:
            raise ValueError(
                "SHA-256 исходного checkpoint не совпадает с configs/lab6.json"
            )
        version_specs = (
            (
                "v1",
                "full",
                "рабочая",
                {"accuracy": 0.8156424581005587, "roc_auc": 0.8594202898550724},
            ),
            (
                "v2",
                "streaming",
                "пробная",
                {"accuracy": 0.8100558659217877, "roc_auc": 0.8541501976284585},
            ),
        )
        for version_id, key, status, metrics in version_specs:
            self._records[version_id] = {
                "version": version_id,
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": digest,
                "model_key": key,
                "metrics": metrics,
                "status": "готовится",
                "history": [
                    {
                        "status": "готовится",
                        "at": utc_now(),
                        "reason": "Проверка хеша и загрузка checkpoint",
                    }
                ],
            }
        for version_id, key, status, metrics in version_specs:
            self._versions[version_id] = self._load_model(
                version_id, path, digest, key, metrics
            )
            self._transition(
                version_id, status, "Модель загружена; назначен начальный статус"
            )
        self._save()

    def _save(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant": self.config.variant,
            "active_version": self._active_id,
            "versions": list(self._records.values()),
        }
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, self.output_path)

    def acquire(self) -> LoadedVersion:
        with self._lock:
            return self._versions[self._active_id]

    def list_versions(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_version": self._active_id,
                "versions": list(self._records.values()),
            }

    def _transition(self, version_id: str, status: str, reason: str) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Неизвестный статус версии: {status}")
        record = self._records[version_id]
        record["status"] = status
        record["history"].append({"status": status, "at": utc_now(), "reason": reason})

    def promote(self, version_id: str) -> dict[str, Any]:
        with self._lock:
            if version_id not in self._versions:
                raise KeyError(version_id)
            if version_id == self._active_id:
                return {"active_version": self._active_id, "traffic_share": 1.0}
            self._previous_id = self._active_id
            self._transition(self._active_id, "снята", f"Продвижение {version_id}")
            self._transition(
                version_id, "рабочая", "Продвижение пробной версии на долю 100%"
            )
            self._active_id = version_id
            self._save()
            return {"active_version": self._active_id, "traffic_share": 1.0}

    def rollback(self, version_id: str) -> dict[str, Any]:
        with self._lock:
            if version_id not in self._versions:
                raise KeyError(version_id)
            if version_id == self._active_id:
                return {"active_version": self._active_id, "traffic_share": 1.0}
            self._transition(self._active_id, "снята", f"Откат на {version_id}")
            self._transition(version_id, "рабочая", "Откат без остановки сервиса")
            self._active_id = version_id
            self._save()
            return {"active_version": self._active_id, "traffic_share": 1.0}

    def register(
        self,
        version_id: str,
        path_text: str,
        digest: str,
        model_key: str,
        metrics: dict[str, float],
    ) -> dict[str, Any]:
        with self._lock:
            if version_id in self._versions:
                raise ValueError(f"Версия {version_id} уже зарегистрирована")
            path = (PROJECT_ROOT / path_text).resolve()
            allowed = (PROJECT_ROOT / "reports" / "LAB3").resolve()
            if allowed not in path.parents:
                raise ValueError("Файл модели должен находиться в reports/LAB3")
            self._records[version_id] = {
                "version": version_id,
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": digest,
                "model_key": model_key,
                "metrics": metrics,
                "status": "готовится",
                "history": [
                    {
                        "status": "готовится",
                        "at": utc_now(),
                        "reason": "Проверка хеша и загрузка модели",
                    }
                ],
            }
            self._save()
            try:
                loaded = self._load_model(version_id, path, digest, model_key, metrics)
            except Exception:
                del self._records[version_id]
                self._save()
                raise
            self._versions[version_id] = loaded
            self._transition(
                version_id,
                "пробная",
                "Проверка контрольной суммы пройдена; модель готова к продвижению",
            )
            self._save()
            return self._records[version_id]


class RequestMetrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.total = 0
        self.success = 0
        self.errors = 0
        self.in_flight = 0
        self.latencies_ms: list[float] = []

    def begin(self):
        with self._lock:
            self.total += 1
            self.in_flight += 1

    def finish(self, success: bool, latency_ms: float):
        with self._lock:
            self.in_flight -= 1
            self.success += int(success)
            self.errors += int(not success)
            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 10000:
                self.latencies_ms = self.latencies_ms[-5000:]

    def snapshot(self):
        with self._lock:
            latencies = sorted(self.latencies_ms)
            p95 = (
                latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
                if latencies
                else 0.0
            )
            return {
                "requests_total": self.total,
                "requests_success": self.success,
                "requests_error": self.errors,
                "requests_in_flight": self.in_flight,
                "success_rate": self.success / self.total if self.total else 1.0,
                "latency_p95_ms": p95,
            }
