# Weed Detector

YOLO-based crop-vs-weed detection service for training, evaluating, and serving a plant-detection model.

## Overview

This project trains a YOLOv8-based model to detect weeds and crops in plant imagery and exposes the trained model through a FastAPI service. It is designed for local experimentation and reproducible training runs, with dataset versioning and experiment tracking backed by DVC and a self-hosted MLflow server. Both store their files in SeaweedFS, an S3-compatible object store that runs in the same Docker Compose stack.

The repository combines:

- a data processing pipeline for downloading and structuring the raw dataset
- YOLO training and evaluation workflows
- a prediction API that serves the production model from the MLflow model registry
- DVC-based versioning for data and model artifacts
- MLflow-based tracking for experiment metadata, parameters, and metrics
- an MLflow model registry with gated promotion (`production` / `fallback` aliases)
- Docker-based runtime setup for local deployment
- Prometheus metrics, Grafana dashboard and alert rules for monitoring the API

## Project structure

```text
weed-detector/
├── README.md
├── pyproject.toml
├── uv.lock
├── docker-compose.yml
├── .env.example
├── .dvc/
├── dvc.yaml
├── configs/
│   ├── config.yaml
│   └── yolo.yaml
├── data/
│   ├── raw/
│   └── processed/
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.nginx
│   ├── mlflow/          # MLflow server image
│   ├── nginx/
│   └── seaweedfs/       # S3 credentials (s3.json, from s3.example.json)
├── docs/
│   ├── API.md
│   └── DEVELOPMENT_PLAN.md
├── models/
│   ├── pretrained/
│   └── trained/
├── monitoring/
│   ├── prometheus.yml
│   ├── alerts.yml
│   └── grafana/
│       ├── provisioning/
│       └── dashboards/
├── notebooks/
├── scripts/
│   └── run.py
├── src/
│   └── weed_detector/
│       ├── api/
│       ├── config.py
│       ├── data/
│       ├── inference/
│       ├── model/
│       ├── training/
│       ├── utils/
│       └── visualization/
├── tests/
└── .gitignore
```

## Requirements

- Python 3.12
- [uv](https://github.com/astral-sh/uv)
- Git
- Docker with Docker Compose (MLflow, SeaweedFS, the API and monitoring run as containers)
- Kaggle access for downloading the dataset used by the training pipeline

## Local setup

1. Clone the repository

```bash
git clone https://github.com/synapsy4/weed-detector.git
cd weed-detector
```

2. Create the project environment and install dependencies

```bash
uv sync
source .venv/bin/activate
```

3. Create a local environment file from the template

```bash
cp .env.example .env
```

4. Fill in the secrets in `.env` (the defaults work for everything else):

```text
S3_SECRET_KEY=<openssl rand -hex 24>
GRAFANA_ADMIN_PASSWORD=<a strong password>
```

5. Create the SeaweedFS credentials file with the same access and secret key as in `.env` (the file is git-ignored)

```bash
cp docker/seaweedfs/s3.example.json docker/seaweedfs/s3.json
```

6. Start the stack. This creates the S3 buckets `mlflow` and `dvc` and starts the MLflow server on `http://localhost:5000`

```bash
docker compose up -d --build
```

7. Give DVC the S3 credentials (stored in the git-ignored `.dvc/config.local`) and pull the tracked data

```bash
uv run dvc remote modify --local storage access_key_id <S3_ACCESS_KEY>
uv run dvc remote modify --local storage secret_access_key <S3_SECRET_KEY>
uv run dvc pull
```

## DVC and MLflow setup

Training runs on the host and talks to the containers through ports bound to `127.0.0.1`:

| Component | Address | Stores |
|-----------|---------|--------|
| MLflow server | `http://localhost:5000` | Runs, params, metrics and the model registry (SQLite in the `mlflow-data` volume) |
| SeaweedFS bucket `mlflow` | via the MLflow server | MLflow artifacts such as weights; clients upload and download through the MLflow server |
| SeaweedFS bucket `dvc` | `http://localhost:8333` (S3 API) | DVC remote `storage` (data and pipeline outputs) |

Both buckets live in the `seaweedfs-data` volume. `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD/UPLOAD=false` in `.env` is required: otherwise MLflow 3 hands out presigned `http://seaweedfs:8333` URLs for large files, and that host name only resolves inside Docker.

Training opens the MLflow run itself (`training_run` in `utils/mlflow`.py); Ultralytics' built-in MLflow callback detects the active run and logs trainer args, per-epoch metrics, plots and the weights into it.

### Training workflow with tracking enabled

```bash
uv run dvc status
uv run python scripts/run.py download
uv run python scripts/run.py preprocess
uv run python scripts/run.py train
uv run python scripts/run.py eval
uv run python scripts/run.py promote
uv run dvc push
```

The `scripts/run.py` CLI is the project entry point for the pipeline stages. DVC calls these same commands to keep the data lifecycle reproducible and consistent (`dvc repro` runs download, preprocess, train, evaluate and promote).

### Continuing training

If `model.model_name` already has trained weights and `train.resume_blocking` is `false`, training continues from the model's `last.pt`. Ultralytics strips the optimizer and epoch state from finished runs, so this is a **warm start**: the weights are reused, but the optimizer and the epoch counter start fresh and `train.epochs` additional epochs are run. The previous `results.csv` is archived as `results_<timestamp>.csv`, and the new MLflow run is tagged `continued_from=<previous run id>`.

### Model registry and promotion

After `train` and `eval`, `promote` decides whether the trained model should serve predictions:

1. The model's **weed recall** on the test split must reach `registry.min_threshold`.
2. The current `production` model is re-evaluated on the *current* test set, and the candidate must beat it by at least `registry.min_improvement`.
3. If both checks pass, the candidate is registered in the MLflow model registry and gets the alias `production`; the previous production version gets the alias `fallback`. The first model above the threshold becomes `production` directly.

Rejected candidates are not registered; the decision is recorded as tags on their MLflow run. To undo a promotion, swap the two aliases:

```bash
uv run python scripts/run.py rollback
```

Registered versions carry tags such as `imgsz`, the test metrics, the DVC data hash (`data_version`) and the git commit.

### Local files vs. registry

| Where | What | Role |
|-------|------|------|
| `models/pretrained/` | Base weights (e.g. `yolov8n.pt`) | Starting point for new training runs |
| `models/trained/<name>/` | `last.pt`, `best.pt`, plots, `metrics.json`, `mlflow_run_id.txt` | Local training workspace and DVC pipeline outputs; `last.pt` is needed for warm starts |
| MLflow model registry | Promoted model versions (`production`, `fallback`) | **Source of truth for serving**; the API never reads `models/` |

## CLI usage

The canonical CLI interface is subcommand based:

```bash
uv run python scripts/run.py download
uv run python scripts/run.py preprocess
uv run python scripts/run.py train
uv run python scripts/run.py eval
uv run python scripts/run.py promote
uv run python scripts/run.py rollback
uv run python scripts/run.py predict --source path/to/image.jpg
```

`predict` is a local development helper and uses the local `best.pt` of the configured model, not the registry.

Common options:

- `--config`: config filename, default `config.yaml`
- `--config-root`: config directory, default `configs`
- `--name`: override the experiment or model name
- `--source`: file or folder path used by `predict`
- `--set KEY=VALUE`: override a config value for this run, e.g. `--set train.epochs=50 --set model.model_name=modelv3` (repeatable; the key must exist in the config)

## Configuration

The main project config is in `configs/config.yaml`. It contains hyperparameters, dataset settings, model names, and path definitions.

```yaml
seed: 99
data:
  test_split: 0.15
  val_split: 0.15
model:
  model_name: modelv0
  pretrained_weights: yolov8n.pt
  imgsz: 512
train:
  epochs: 2
  batch_size: 16
  resume_blocking: false
paths:
  raw_dir: data/raw
  raw_data_dir: data/raw/agri_data/data
  processed_data_dir: data/processed
  yolo_yaml_path: configs/yolo.yaml
  models_pretrained_dir: models/pretrained
  models_trained_dir: models/trained
registry:
  model_name: weed-detector   # name in the MLflow model registry
  metric: weed_recall         # promotion metric (test split)
  min_threshold: 0.3          # absolute minimum
  min_improvement: 0.01       # required gain over the production model
```

## Prediction API

The project includes a FastAPI service for inference. It loads its model from the MLflow model registry: the version with the alias `production`, or, if that cannot be loaded, the one with the alias `fallback`. Downloaded versions are cached on disk, so a restart while the registry is unreachable still serves the last-known-good model. There is deliberately **no pretrained fallback**: without a registered model the API starts anyway, but `/ready` and `/predict` answer `503` until a model can be loaded. It keeps retrying in the background and picks up newly promoted versions automatically.

Start the API locally (it reads the registry at `MLFLOW_TRACKING_URI`, so the `mlflow` container must be running):

```bash
uv run uvicorn weed_detector.api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`: liveness, always 200; reports whether a model is loaded and which version
- `GET /ready`: readiness, 200 only if a model is loaded, otherwise 503 with the reason
- `POST /predict`: predictions; the response includes `model_name` and `model_version`
- `GET /metrics`: Prometheus metrics (see [Monitoring](#monitoring)); answers 404 through nginx and is only scraped inside the Docker network
- `GET /docs`: interactive API docs
- `POST /admin/reload`: re-check the registry immediately; requires the `X-Admin-Token` header and is disabled unless `ADMIN_TOKEN` is set (not exposed through nginx)

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/image.jpg" \
  -F "conf_threshold=0.25"
```

Runtime settings (environment variables):

| Variable | Default | Purpose |
|----------|---------|---------|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Registry URL; the api container uses `http://mlflow:5000` |
| `MODEL_CACHE_DIR` | `~/.cache/weed-detector/models` (`/var/cache/weed-detector/models` in Docker) | Cache of downloaded model versions |
| `MODEL_REFRESH_SECONDS` | `300` | Registry check interval while `production` is served |
| `MODEL_RETRY_SECONDS` | `30` | Check interval while no model or only `fallback` is served |
| `ADMIN_TOKEN` | empty (disabled) | Enables `/admin/reload` |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` / `_BACKOFF_FACTOR` / `_TIMEOUT` | `7` / `2` / `120` (`2` / `1` / `10` in compose) | MLflow client retries; kept short in compose so a registry outage falls back to the cached model within seconds |

## Docker and local deployment

The project includes Docker and nginx configuration for a local deployment stack:

```bash
docker compose up --build
```

| Service | Address | Purpose |
|---------|---------|---------|
| `nginx` | `http://localhost:8080`, `https://localhost:8443` | Reverse proxy in front of the API |
| `api` | internal `api:8000` | Prediction API; keeps downloaded models in the `model-cache` volume, healthcheck on `/ready` |
| `mlflow` | `http://localhost:5000` | Tracking server and model registry (UI in the browser) |
| `seaweedfs` | `http://localhost:8333` | S3 storage for MLflow artifacts and the DVC remote |
| `s3-init` | - | One-shot container that creates the buckets, then exits |
| `prometheus`, `grafana` | see [Monitoring](#monitoring) | Metrics and dashboard |

Host ports other than nginx are bound to `127.0.0.1`. Settings come from `.env` at runtime and are never baked into the images. nginx resolves `api` through Docker's DNS for every request, so rebuilding only the API (`docker compose up -d --build api`) does not require an nginx restart.

## Monitoring

`docker compose up` starts a small monitoring stack next to the API:

| Service | URL | Purpose |
|---------|-----|---------|
| Prometheus | `http://localhost:9090` | Scrapes `api:8000/metrics` every 15 s, evaluates the alert rules |
| Grafana | `http://localhost:3000` | Provisioned data source and the `Weed Detector` dashboard |

Both ports are bound to `127.0.0.1` only. Prometheus reaches the API directly inside the Docker network; `/metrics` is deliberately blocked at nginx (404 on ports 8080 and 8443).

Setup: set `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` in `.env` (see `.env.example`). Compose refuses to start without the password.

**Metrics** (defined in `api/routes/predict.py`, HTTP metrics recorded by the middleware in `api/main.py`; scrapes of `/metrics` itself are not counted):

- `weed_detector_http_requests_total{method,endpoint,status_code}` and `weed_detector_http_request_duration_seconds{method,endpoint}`; `endpoint` is the route template, unknown URLs share the label `unmatched`
- `weed_detector_predictions_total`, `weed_detector_prediction_class_total{class_name}`, `weed_detector_prediction_confidence`
- `weed_detector_model_loaded` and `weed_detector_model_info{model_name,version,alias}`
- default `process_*` metrics (memory, CPU) of the API process

**Dashboard.** `monitoring/grafana/dashboards/weed-detector.json` is provisioned and read-only in the UI. To change it, edit the dashboard in Grafana, choose *Export -> Export as JSON* (leave "export for sharing externally" off), overwrite the file and keep its `uid`. Grafana picks up the change within 30 seconds.

**Alert rules** (`monitoring/alerts.yml`): `ApiDown`, `ModelNotLoaded`, `ServingFallbackModel`, `HighErrorRate`, `SlowPredictions`, `HighApiMemory`. They show up on `http://localhost:9090/alerts`. No notification channel (Alertmanager) is configured yet, so nothing is sent automatically; the latency and memory thresholds are starting values to tune.

## Dataset

The training dataset is the Kaggle crop-and-weed detection dataset, with annotations in YOLO text format. The class mapping is:

- `0`: crop
- `1`: weed

## Code quality

Run the project linting and test checks with:

```bash
uv run pre-commit run --all-files
```

If you want the hooks to run automatically on each commit:

```bash
uv run pre-commit install
```

## Notes

- Training outputs and large assets are intentionally kept out of Git and handled through DVC; promoted models additionally live in the MLflow model registry.
- MLflow logs training parameters, metrics (including the test-split metrics from `eval`), and artifacts to the experiment `MLFLOW_EXPERIMENT_NAME` on the self-hosted server.
- The repo is structured so that the training script stays focused on training orchestration, while DVC and MLflow integration is handled in dedicated utility modules.


