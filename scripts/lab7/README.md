# ЛР 7: пакетный сервис и мониторинг дрейфа

Запустить сервис:

```powershell
python -m uvicorn scripts.lab7.service:app --host 127.0.0.1 --port 8002 --workers 1
```

`POST /predict/batch` принимает JSON-массив объектов профиля Titanic. Пример тела:

```json
[
  {
    "Age": 29,
    "Fare": 26,
    "SibSp": 0,
    "Parch": 0,
    "Pclass": 2,
    "Sex": "female",
    "Embarked": "S"
  }
]
```

Параметр `workers` задаёт число исполнителей joblib, например `POST /predict/batch?workers=4`. Допустимый максимум описан в `configs/lab7.json` и ограничивается числом ядер.

Полный бенчмарк, контрактные проверки и дрейфовые прогоны запускаются командой:

```powershell
python -m scripts.lab7.run_checks
```

Скрипт на время проверки запускает и останавливает сервис на порту 8002. Результаты сохраняются в `reports/LAB7/`: бенчмарк с прогревом и повторами, метрики каждого окна, JSON отчёты Evidently, сводка прогона и человекочитаемый отчёт. Запуск регистрируется в MLflow.
