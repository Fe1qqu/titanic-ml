import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.lab8.config import Lab8Config, PROJECT_ROOT


def source_path(config, source):
    value = config.real_data if source == "real" else config.synthetic_data
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_frame(config, source):
    path = source_path(config, source)
    if not path.is_file():
        raise FileNotFoundError(f"Файл источника не найден: {path}")
    return pd.read_csv(path)


def score_frame(frame, seed=42):
    columns = ["Age", "Fare", "SibSp", "Parch", "Pclass", "Sex", "Embarked"]
    frame = frame.dropna(subset=["Survived"])
    X, y = frame[columns], frame["Survived"].astype(int)
    num, cat = ["Age", "Fare", "SibSp", "Parch"], ["Pclass", "Sex", "Embarked"]
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat,
            ),
        ]
    )
    model = Pipeline(
        [
            ("prep", prep),
            ("model", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    a, b, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    model.fit(a, ya)
    return {
        "accuracy": float(accuracy_score(yb, model.predict(b))),
        "roc_auc": float(roc_auc_score(yb, model.predict_proba(b)[:, 1])),
        "rows": int(len(frame)),
    }


def alert_write(config, metric, value, threshold, force=False):
    path = PROJECT_ROOT / config.output_dir / "alerts_sample.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    last = None
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item.get("metric") == metric:
                    last = item
            except ValueError:
                pass
    now = datetime.now(timezone.utc)
    if not force and last:
        previous = datetime.fromisoformat(last["timestamp"])
        if (now - previous).total_seconds() < config.alert_thresholds.cooldown_seconds:
            return False
    item = {
        "timestamp": now.isoformat(timespec="seconds"),
        "metric": metric,
        "value": float(value),
        "threshold": float(threshold),
        "level": "warning",
        "action": "logged",
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return True


def run_evaluate(config, source):
    result = score_frame(load_frame(config, source), config.random_state)
    output = PROJECT_ROOT / config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    import mlflow

    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment("Lab8_Baseline_Evaluation")
    with mlflow.start_run(run_name=f"{source}_seed_{config.random_state}") as run:
        mlflow.log_params(
            {
                "source": source,
                "seed": config.random_state,
                "model": "LogisticRegression",
            }
        )
        mlflow.log_metrics({key: float(result[key]) for key in ("accuracy", "roc_auc")})
        result["mlflow_run_id"] = run.info.run_id
    (output / f"evaluation_{source}.json").write_text(
        json.dumps({"source": source, **result}, indent=2) + "\n", encoding="utf-8"
    )
    return result


def run_monitor(config, source):
    from scripts.lab5.metrics import calculate_categorical_psi, calculate_numeric_psi

    reference, current = load_frame(config, "real"), load_frame(config, source)
    values = {}
    for column in ["Age", "Fare", "Pclass", "Sex", "Embarked"]:
        if pd.api.types.is_numeric_dtype(reference[column]):
            values[column] = float(
                calculate_numeric_psi(reference[column], current[column])
            )
        else:
            values[column] = float(
                calculate_categorical_psi(reference[column], current[column])
            )
    value = max(values.values())
    fired = (
        alert_write(config, "max_feature_psi", value, config.alert_thresholds.drift_psi)
        if value > config.alert_thresholds.drift_psi
        else False
    )
    return {"per_feature_psi": values, "max_feature_psi": value, "alert_fired": fired}


def orchestrate(config_path="configs/lab8.json", source=None, command="evaluate"):
    config = Lab8Config.load(config_path)
    chosen = source or config.source
    if command == "generate":
        from scripts.lab5.config import load_config
        from scripts.lab5.generator import generate_synthetic_data

        generator_config = load_config()
        reference = pd.read_csv(PROJECT_ROOT / generator_config.dataset_path)
        data = generate_synthetic_data(reference, generator_config)
        destination = source_path(config, "synthetic")
        destination.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(destination, index=False, lineterminator="\n", float_format="%.10g")
        print(destination)
    elif command == "monitor":
        print(json.dumps(run_monitor(config, chosen), ensure_ascii=False))
    elif command == "serve":
        import uvicorn
        from scripts.lab6.config import load_config

        service_config = load_config()
        uvicorn.run(
            "scripts.lab6.service:app",
            host=service_config.runtime.host,
            port=service_config.runtime.port,
            workers=1,
        )
    elif command == "train_ml":
        from scripts.lab2.config import load_config
        from scripts.lab2.experiment import run_worker

        base = load_config()
        target = source_path(config, chosen)
        run_config = base.model_copy(
            update={
                "dataset_path": str(target),
                "output_dir": f"reports/LAB8/{chosen}/ml",
            }
        )
        run_worker("full", run_config)
        run_worker("chunked", run_config)
        import mlflow

        result_dir = PROJECT_ROOT / run_config.output_dir
        mlflow.set_tracking_uri(run_config.mlflow.tracking_uri)
        mlflow.set_experiment(f"Lab8_{chosen}_SGD")
        run_ids = {}
        for mode in ("full", "chunked"):
            result_path = result_dir / f".worker_{mode}.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            with mlflow.start_run(run_name=f"{chosen}_{mode}") as active_run:
                mlflow.log_params(
                    {"source": chosen, "mode": mode, "seed": run_config.random_state}
                )
                mlflow.log_metrics(
                    {
                        key: float(result["metrics"][key]["value"])
                        for key in ("accuracy", "f1", "roc_auc")
                    }
                )
                mlflow.log_artifact(str(result_path), artifact_path="worker_result")
                mlflow.log_artifact(result["model_path"], artifact_path="model")
                run_ids[mode] = active_run.info.run_id
        (result_dir / "mlflow_runs.json").write_text(
            json.dumps(run_ids, indent=2) + "\n", encoding="utf-8"
        )
        print(f"ML full/chunked завершены для {chosen}")
    elif command == "train_dl":
        from scripts.lab3.config import load_config
        from scripts.lab3.experiment import run_experiment

        base = load_config()
        run_config = base.model_copy(
            update={
                "dataset_path": str(source_path(config, chosen)),
                "output_dir": f"reports/LAB8/{chosen}/dl",
            }
        )
        run_experiment(run_config)
    elif command == "train_validator":
        from scripts.lab4.config import load_config
        from scripts.lab4.experiment import run_experiment

        base = load_config()
        run_config = base.model_copy(
            update={
                "dataset_path": str(source_path(config, chosen)),
                "output_dir": f"reports/LAB8/{chosen}/validator",
            }
        )
        run_experiment(run_config)
    else:
        metrics = run_evaluate(config, chosen)
        print(
            json.dumps(
                {"command": command, "source": chosen, **metrics}, ensure_ascii=False
            )
        )


def _entry(command):
    parser = argparse.ArgumentParser(prog=command)
    parser.add_argument("--config", default="configs/lab8.json")
    parser.add_argument("--source", choices=["real", "synthetic"])
    args = parser.parse_args()
    try:
        orchestrate(args.config, args.source, command)
    except Exception as error:
        print(f"Ошибка конфигурации/запуска: {error}", file=sys.stderr)
        raise SystemExit(2) from error


def train_ml():
    _entry("train_ml")


def train_dl():
    _entry("train_dl")


def train_validator():
    _entry("train_validator")


def generate():
    _entry("generate")


def serve():
    _entry("serve")


def evaluate():
    _entry("evaluate")


def monitor():
    _entry("monitor")


def main():
    _entry("evaluate")


if __name__ == "__main__":
    main()
