import hmac
import os
import threading

from dotenv import load_dotenv

load_dotenv()

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "text-classification"
ACCESS_CODE = os.getenv("ACCESS_CODE", "")  # empty means no code is asked for
# Same names as in train.py; kept here so the API starts without importing PyTorch.
STRATEGIES = {
    "frozen": "Frozen Backbone",
    "lora": "LoRA (r=16)",
    "full": "Full Fine-tune",
}
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]

app = FastAPI(title="ML Training Pipeline API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Access-Code"],
)

client = MlflowClient(tracking_uri=TRACKING_URI)
active: set[str] = set()  # strategies currently training in this server process
lock = threading.Lock()


def check_access(x_access_code: str = Header(default="")):
    if ACCESS_CODE and not hmac.compare_digest(x_access_code.encode(), ACCESS_CODE.encode()):
        raise HTTPException(status_code=401, detail="Access code required")


class TrainRequest(BaseModel):
    strategy: str
    epochs: int = Field(3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "tracking_uri": TRACKING_URI}


@app.get("/runs")
def get_runs():
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return {"runs": [], "training": sorted(active)}

    found = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=200,
    )
    latest = {}  # newest finished run per strategy
    for run in found:
        name = run.data.tags.get("strategy")
        if name and name not in latest:
            latest[name] = run

    runs = []
    for name in STRATEGIES.values():
        run = latest.get(name)
        if run is None:
            continue
        m, p = run.data.metrics, run.data.params
        runs.append(
            {
                "strategy": name,
                "val_f1": round(m.get("val_f1", 0.0), 4),
                "val_accuracy": round(m.get("val_accuracy", 0.0), 4),
                "train_loss": round(m.get("train_loss", 0.0), 4),
                "training_time_min": round(m.get("training_time_min", 0.0), 1),
                "trainable_params": f"{int(p.get('trainable_params', 0)):,}",
                "epochs": int(p.get("epochs", 0)),
                "run_id": run.info.run_id,
            }
        )
    return {"runs": runs, "training": sorted(active)}


def train_job(strategy: str, epochs: int):
    try:
        from train import run_training  # imported here: loads PyTorch only when needed

        run_training(strategy, epochs)
    except Exception as exc:  # the MLflow run is marked FAILED by train.py's context manager
        print(f"Training failed for {strategy}: {exc}", flush=True)
    finally:
        active.discard(strategy)


@app.post("/train", status_code=202, dependencies=[Depends(check_access)])
def start_training(req: TrainRequest, background_tasks: BackgroundTasks):
    if req.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"Unknown strategy. Use one of {list(STRATEGIES)}.")
    with lock:
        if active:  # one run at a time: training uses all CPU cores
            raise HTTPException(status_code=409, detail="A training run is already in progress.")
        active.add(req.strategy)
    background_tasks.add_task(train_job, req.strategy, req.epochs)
    return {"status": "started", "strategy": req.strategy, "epochs": req.epochs}