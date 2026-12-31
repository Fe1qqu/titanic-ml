import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import FastAPI
from fastapi.responses import FileResponse

from scripts.lab6.config import PROJECT_ROOT, load_config

CONFIG = load_config()
LOG_PATH = PROJECT_ROOT / "reports" / "LAB6" / "monitor.jsonl"
PLOT_PATH = PROJECT_ROOT / "reports" / "LAB6" / "monitor_metrics.png"
SERVICE_URL = f"http://{CONFIG.runtime.host}:{CONFIG.runtime.port}"
samples: list[dict] = []
latest: dict = {"status": "starting"}


async def collect_once() -> dict:
    global latest
    async with httpx.AsyncClient(timeout=5) as client:
        health, metrics, models = await asyncio.gather(
            client.get(f"{SERVICE_URL}/health"),
            client.get(f"{SERVICE_URL}/metrics"),
            client.get(f"{SERVICE_URL}/models"),
        )
    point = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "health": health.json(),
        "metrics": metrics.json(),
        "active_version": models.json()["active_version"],
        "status": "ok"
        if health.status_code == metrics.status_code == models.status_code == 200
        else "error",
    }
    samples.append(point)
    if len(samples) > 500:
        del samples[:-500]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(point, ensure_ascii=False) + "\n")
    latest = point
    render_plot()
    return point


def render_plot() -> None:
    if not samples:
        return
    elapsed = list(range(len(samples)))
    success = [sample["metrics"].get("success_rate", 0) * 100 for sample in samples]
    latency = [sample["metrics"].get("latency_p95_ms", 0) for sample in samples]
    figure, left = plt.subplots(figsize=(8, 4))
    left.plot(elapsed, success, color="#1769aa", label="Успешные запросы, %")
    left.set_ylim(0, 101)
    left.set_xlabel("Снимок мониторинга")
    left.set_ylabel("Успешные запросы, %")
    right = left.twinx()
    right.plot(elapsed, latency, color="#d1495b", label="Задержка p95, мс")
    right.set_ylabel("Задержка p95, мс")
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=120)
    plt.close(figure)


async def polling_loop():
    while True:
        try:
            await collect_once()
        except (
            Exception
        ) as error:  # Monitor records service outages instead of terminating.
            point = {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "status": "error",
                "detail": str(error),
            }
            samples.append(point)
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(point, ensure_ascii=False) + "\n")
            latest.update(point)
        await asyncio.sleep(CONFIG.runtime.monitor_interval_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(polling_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Titanic service monitor", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "monitored_service": SERVICE_URL}


@app.get("/state")
def state():
    return latest


@app.get("/plot.png")
def plot():
    if not PLOT_PATH.is_file():
        return {"detail": "График появится после первого снимка"}
    return FileResponse(PLOT_PATH, media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "scripts.lab6.monitor:app",
        host=CONFIG.runtime.host,
        port=CONFIG.runtime.port + 1,
        workers=1,
    )
