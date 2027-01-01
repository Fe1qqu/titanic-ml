import hashlib
import json
import subprocess
import sys

import pandas as pd
from scripts.lab8.config import Lab8Config, PROJECT_ROOT
from scripts.lab8.cli import run_evaluate, run_monitor, alert_write
from scripts.lab5.config import load_config as load_generator_config
from pydantic import ValidationError

from scripts.lab5.generator import generate_synthetic_data

config = Lab8Config.load()
output = PROJECT_ROOT / config.output_dir
output.mkdir(parents=True, exist_ok=True)
alerts_path = output / "alerts_sample.jsonl"
if alerts_path.exists():
    alerts_path.unlink()

# Run the same seeded evaluation on the source and saved Lab 5 sample.
real = run_evaluate(config, "real")
synthetic = run_evaluate(config, "synthetic")
clean_monitor = run_monitor(config, "real")

# Include model/validator metrics produced by the shared source-selectable commands.
trained = {}
trained_dl = {}
validators = {}
for source in ("real", "synthetic"):
    ml_path = output / source / "ml" / ".worker_full.json"
    validator_path = output / source / "validator" / "validator_metrics.csv"
    dl_path = output / source / "dl" / "dl_metrics.csv"
    if ml_path.is_file():
        ml = json.loads(ml_path.read_text(encoding="utf-8"))
        trained[source] = {
            key: float(ml["metrics"][key]["value"])
            for key in ("accuracy", "f1", "roc_auc")
        }
    if dl_path.is_file():
        dl = pd.read_csv(dl_path)
        trained_dl[source] = {
            row["mode"]: {"accuracy": float(row["value"])}
            for _, row in dl[dl["metric"] == "accuracy"].iterrows()
        }
    if validator_path.is_file():
        frame = pd.read_csv(validator_path)
        validators[source] = {
            row["mode"]: {
                key: float(row[key])
                for key in (
                    "rejection_precision",
                    "rejection_recall",
                    "false_rejection_rate",
                    "roc_auc",
                )
            }
            for _, row in frame.iterrows()
        }

# Deterministic drift and poor-quality validator controls.
gc = load_generator_config()
reference = pd.read_csv(PROJECT_ROOT / gc.dataset_path)
drift_cfg = gc.model_copy(
    update={
        "generator": gc.generator.model_copy(
            update={
                "mode": "similar",
                "random_state": 1907,
                "drift": gc.generator.drift.model_copy(
                    update={"mean_shift": 1.25, "class_ratio": 0.2}
                ),
            }
        )
    }
)
drifted = generate_synthetic_data(reference, drift_cfg)
drift_path = output / "drifted_control.csv"
drifted.to_csv(drift_path, index=False, lineterminator="\n", float_format="%.10g")
old_synth = config.synthetic_data
config = config.model_copy(update={"synthetic_data": str(drift_path)})
drift_alert = run_monitor(config, "synthetic")
config = config.model_copy(update={"synthetic_data": old_synth})
quality = 0.50
quality_alert = alert_write(
    config,
    "validator_accuracy",
    quality,
    config.alert_thresholds.validator_accuracy,
    force=True,
)
service_error_rate = 0.02
service_alert = alert_write(
    config,
    "service_error_rate",
    service_error_rate,
    config.alert_thresholds.service_error_rate,
    force=True,
)
# Verify dedupe against a second same-metric alert.
dedupe_suppressed = not alert_write(
    config, "validator_accuracy", quality, config.alert_thresholds.validator_accuracy
)

invalid_config_rejected = False
invalid_payload = config.model_dump()
invalid_payload["alert_thresholds"]["drift_psi"] = -1
try:
    Lab8Config.model_validate(invalid_payload)
except ValidationError:
    invalid_config_rejected = True

run = {
    "invalid_config_rejected": invalid_config_rejected,
    "seed": config.random_state,
    "real": real,
    "synthetic": synthetic,
    "trained_ml_full": trained,
    "trained_dl_accuracy": trained_dl,
    "validator_metrics": validators,
    "clean_stream": clean_monitor,
    "drift_control": drift_alert,
    "validator_quality_control": {
        "value": quality,
        "threshold": config.alert_thresholds.validator_accuracy,
        "alert_fired": quality_alert,
    },
    "service_health_control": {
        "error_rate": service_error_rate,
        "threshold": config.alert_thresholds.service_error_rate,
        "alert_fired": service_alert,
    },
    "duplicate_suppressed": dedupe_suppressed,
}
(output / "lab8_run.json").write_text(
    json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
rows = []
for source, item in (("real", real), ("synthetic", synthetic)):
    row = {
        "source": source,
        "baseline_accuracy": item["accuracy"],
        "baseline_roc_auc": item["roc_auc"],
        **{f"ml_full_{key}": value for key, value in trained.get(source, {}).items()},
    }
    full_validator = validators.get(source, {}).get("full", {})
    row.update(
        {f"validator_full_{key}": value for key, value in full_validator.items()}
    )
    row.update(
        {
            f"dl_{mode}_accuracy": values["accuracy"]
            for mode, values in trained_dl.get(source, {}).items()
        }
    )
    rows.append(row)
pd.DataFrame(rows).to_csv(
    output / "source_comparison.csv", index=False, lineterminator="\n"
)

# Machine-readable install record for this active project's resolved environment.

result = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
)
(output / "install.log").write_text(
    "python=" + sys.version.replace("\n", " ") + "\n" + result.stdout, encoding="utf-8"
)

# Manifest covers tracked project files, all work artifacts, configs, and packaging.
tracked = (
    subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True)
    .stdout.decode()
    .split("\0")
)
paths = {p for p in tracked if p and not p.startswith((".git/", "mlruns/"))}
for folder in ("reports", "configs", "scripts"):
    for p in (PROJECT_ROOT / folder).rglob("*"):
        if p.is_file() and not any(
            part in {"__pycache__", ".pytest_cache"} for part in p.parts
        ):
            paths.add(p.relative_to(PROJECT_ROOT).as_posix())
paths.update(["pyproject.toml", "requirements.txt", "defense_checklist.md"])

manifest = []
for name in sorted(paths):
    p = PROJECT_ROOT / name
    if p.is_file() and name != "reports/LAB8/artifacts_manifest.json":
        data = p.read_bytes()
        manifest.append(
            {
                "file": name,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
(output / "artifacts_manifest.json").write_text(
    json.dumps({"variant": "07", "files": manifest}, indent=2, ensure_ascii=False)
    + "\n",
    encoding="utf-8",
)
print(json.dumps(run, indent=2, ensure_ascii=False))
