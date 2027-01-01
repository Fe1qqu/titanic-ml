# ЛР 8: общий запуск и алерты

Установка окружения Windows из корня репозитория:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

`requirements.txt` задаёт CUDA-колёса PyTorch для индекса cu126. Точки входа пакета:

```powershell
train_ml --config configs/lab8.json --source real
train_dl --config configs/lab8.json --source synthetic
train_validator --config configs/lab8.json --source real
generate --config configs/lab8.json --source synthetic
serve --config configs/lab8.json --source real
evaluate --config configs/lab8.json --source real
monitor --config configs/lab8.json --source synthetic
```

Каждая команда принимает Pydantic-конфигурацию и источник `real` или `synthetic`. `train_ml` запускает full/chunked SGD, `train_dl` — эксперимент MLP ЛР 3, `train_validator` — проверку ЛР 4; результаты этих команд сохраняются в `reports/LAB8/{источник}/`. `evaluate` строит воспроизводимую LogisticRegression baseline-оценку для сравнения источников.

Сквозной сценарий, чистый/дрейфующий поток, контроль деградации валидатора и здоровья сервиса, подавление повтора, журнал установки и манифест:

```powershell
python -m scripts.lab8.run_checks
```
