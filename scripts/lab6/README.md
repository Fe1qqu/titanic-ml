# ЛР 6: запуск сервиса и проверки

Из корня репозитория в активном окружении проекта:

```powershell
python -m uvicorn scripts.lab6.service:app --host 127.0.0.1 --port 8000 --workers 1
```

Во втором терминале запустить монитор:

```powershell
python -m scripts.lab6.monitor
```

В третьем терминале выполнить контрактные проверки и нагрузку:

```powershell
python -m scripts.lab6.run_checks
```

Скрипт делает 100 запросов к каждому основному адресу, проверяет 422 и отказ версии с несовпадающим SHA-256, затем отправляет 1000 запросов к `/predict` одновременно с продвижением и откатом. Успешный прогон создаёт `reports/LAB6/lab6_report.md`, `service_tests.log`, `drill.json`, `registry.json` и MLflow run. Монитор пишет `monitor.jsonl` и `monitor_metrics.png`; его API доступно на порту 8001.

Для запросов в `/predict` отправляйте JSON, например:

```json
{"Age": 29, "Fare": 26, "SibSp": 0, "Parch": 0, "Pclass": 2, "Sex": "female", "Embarked": "S"}
```

Все поля обязательны; `Age`, `Fare` и `Embarked` могут иметь значение `null`, остальные поля должны соответствовать типам и диапазонам Titanic.
