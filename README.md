# FL-XAI Intrusion Detection for IIoT — reproduction with CI/CD

Reproduction of *"A Federated and Explainable Machine Learning Framework for Robust
Intrusion Detection and Network Security Enhancement in Industrial Internet of Things
(IIoT) Environments"* (ICECTE 2026), on the **Edge-IIoTset** ML dataset, with a
GitHub Actions pipeline that retrains the models and republishes a results web page
on every push.

**Novelty** (see [NOVELTY.md](NOVELTY.md)): an honest re-evaluation that removes two
leaks in the paper's setup, a true zero-day test (each attack hidden from training in
turn), an "Unknown attack" answer, and a **Detect attacks** web page that classifies
traffic records.

**Docker:** the website and a Flask REST API run together with Docker Compose
(`docker compose up --build -d`); the training pipeline can also run in Docker.
See [Run with Docker](#run-with-docker).

The ML code (`src/`, the notebook and `docs/`) is based on
[fahadsid1770/FL-XAI-Intrusion-Detection-IIoT](https://github.com/fahadsid1770/FL-XAI-Intrusion-Detection-IIoT).
The paper PDF is in `docs/`.

## How it works

```
you edit code  ->  git push  ->  GitHub Actions
                                   1. test    : Python tests + TypeScript type-check/build
                                   2. train   : runs scripts/run_pipeline.py on the real dataset
                                                -> results.json (fails if accuracy < 0.90)
                                                + detector.json (model for the Detect page)
                                   3. docker  : builds the 3 Docker images, starts website + API
                                                with Docker Compose, checks the API answers
                                   4. deploy  : checks the browser detector matches Python,
                                                builds the TypeScript page, publishes it on GitHub Pages
```

The page has three views:

| View | Shows |
|---|---|
| Paper reproduction | Scores of every model vs the paper, confusion matrix, SHAP, federated simulation, settings |
| Zero-day study (novelty) | The two leaks, unseen-attack results for 12 attacks, six "Unknown attack" detectors compared |
| Detect attacks | Enter a record, pick a real example, or upload a CSV: answers Normal, the attack type, or Unknown attack |

The page shows the commit (ID, message, author, time) and every setting it was built
from, and highlights any hyperparameter that differs from the paper's Table I. So a
change you push shows up on the page once the pipeline finishes.

Pull requests run the **test** job and build the Docker images.

## Architecture

```
 Browser (http://localhost:8080)                      Docker Compose network
 ┌──────────────────────────────┐   GET  /          ┌──────────────────────────┐
 │ TypeScript page (Vite build) │ ◄───────────────── │ frontend: nginx, port 80 │ 8080:80
 │  · Paper reproduction        │   results.json     └──────────────────────────┘
 │  · Zero-day study            │   detector.json
 │  · Detect attacks ───────────┼── POST /api/detect ┌──────────────────────────┐
 │        ◄── JSON verdicts ────┼─────────────────── │ backend: Flask + gunicorn│ 5000:5000
 └──────────────────────────────┘   (CORS: only      │  reads detector.json     │
                                     localhost:8080) └──────────────────────────┘
 pipeline (optional, profile "train"): python scripts/run_pipeline.py
   -> frontend/public/results.json + detector.json (mounted into backend)
```

The browser calls the API at `localhost:5000` (not the container name `backend`),
because the page runs on your computer, outside the Docker network. On GitHub Pages
there is no backend, so the Detect page runs the same model inside the browser.

## Repository layout

| Path | What it is |
|---|---|
| `src/` | The pipeline: preprocessing, SMOTE, models, calibration, SHAP, federated simulation |
| `src/config.py` | All settings (seed, split, hyperparameters from the paper's Table I, novelty switches) |
| `src/detector.py` | Trains and exports the small model used by the Detect attacks page |
| `experiments/zero_day.py` | Novelty experiments (about 100 minutes); results in `experiments/results/` |
| `NOVELTY.md` | Novelty write-up with all results |
| `scripts/run_pipeline.py` | Runs everything and writes `frontend/public/results.json` and `detector.json` |
| `scripts/compress_dataset.py` | Makes `data/ML-EdgeIIoT-dataset.csv.gz` (GitHub rejects files > 100 MB) |
| `data/` | The dataset (`.csv.gz` is committed; the plain `.csv` is git-ignored) |
| `tests/` | Pytest tests (use a tiny synthetic dataset with the real 63-column schema) |
| `frontend/` | TypeScript + HTML + CSS page (Vite); `src/detector.ts` runs the model in the browser |
| `backend/` | Flask REST API (`app.py`) and its detector (`detector_core.py`), Dockerfile |
| `frontend/Dockerfile`, `frontend/nginx.conf` | Builds the page and serves it with nginx |
| `Dockerfile` (root) | Image for the training pipeline (optional) |
| `compose.yaml` | Runs website + API (and the pipeline with `--profile train`) |
| `scripts/docker_smoke_test.py` | Checks the running containers (used by CI) |
| `DEPLOYMENT.md` | Deployment / reproducibility write-up for the paper |
| `.github/workflows/ci-cd.yml` | The CI/CD pipeline |
| `FL-XAI-intrusion-detection.ipynb` | Original notebook (optional, for exploring) |
| `docs/` | Paper PDF and the original implementation checklist |

## Run locally (Windows, VS Code terminal)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt

python -m pytest                      # tests (about 1-2 minutes)
python scripts/run_pipeline.py        # full pipeline on the real dataset

cd frontend
npm install
npm run verify-detector               # browser detector gives the same answers as Python
npm run dev                           # open the address it prints to see the page
```

Novelty experiments (optional, about 100 minutes): `python experiments/zero_day.py`.

Flask API without Docker: `python backend/app.py` (then `http://localhost:5000/api/health`).

## Run with Docker

Needs Docker Desktop running, and `frontend/public/results.json` + `detector.json`
(made by `python scripts/run_pipeline.py`, or by the pipeline container below).

```powershell
docker compose up --build -d     # build and start website + API
docker compose ps                # both "Up"; backend "(healthy)"
python scripts/docker_smoke_test.py   # optional check
docker compose logs -f           # watch logs (Ctrl+C to stop watching)
docker compose down              # stop and remove the containers
```

- Website: http://localhost:8080 (the **Detect attacks** tab uses the Flask API)
- API: http://localhost:5000/api/health, http://localhost:5000/api/model

Re-train inside Docker (about 20 minutes, writes into your project folder):

```powershell
docker compose --profile train run --rm pipeline
docker compose up --build -d
```

## Verified result (real dataset)

Measured on the real `ML-EdgeIIoT-dataset.csv` before publishing this repository
(Python 3.12, 2 CPU cores; the full pipeline took about 21 minutes):

| Model | Accuracy | F1 |
|---|---|---|
| Random Forest | 0.9299 | 0.9302 |
| CatBoost | 0.9341 | 0.9349 |
| XGBoost | 0.9450 | 0.9457 |
| LGBM | 0.9456 | 0.9464 |
| Hybrid XGB-LGBM | 0.9464 | 0.9472 |
| **Hybrid XGB-LGBM (calibrated)** | **0.9461** | **0.9469** |
| Federated (4 non-IID clients) | 0.9365 | 0.9370 |

Paper (hybrid): accuracy 0.9371, F1 0.9374 — this run is about 0.9 points higher.
The live page always shows the numbers from the latest push.

## Known differences from the paper

Small differences from the paper's numbers are expected:

- **Classes.** This code keeps 13 classes. The paper's Fig. 1 shows about 8 classes
  (the largest, 49,396 rows, appears to be the four DDoS types merged), so the task here
  is not identical.
- **SMOTE before the split.** Like the paper, SMOTE is applied to the whole dataset
  before the 80/20 split by default, so about half of the test rows are synthetic. This
  makes the scores optimistic: see NOVELTY.md (switch: `SMOTE_BEFORE_SPLIT`).
- **"0" / "0.0" artifact.** The dataset spells an empty field differently in normal and
  attack traffic, which leaks the label. Kept by default to match the paper; fixed with
  `FIX_ABSENCE_ARTIFACT = True`. Removing both leaks lowers accuracy from 94.50% to
  92.95% (3 seeds).
- **Seed.** The paper does not state a random seed; `42` is used here.
- **Hyperparameters** are taken directly from the paper's Table I (no Optuna search is
  run in the pipeline; `src/optimization.py` is kept for reference).
- **Federated simulation.** If a client's Dirichlet shard has no rows of a class, that
  client's model gives that class probability 0 instead of crashing. With the paper's
  settings every client gets every class, so results are unchanged.

## Data notes

- Dataset: `ML-EdgeIIoT-dataset.csv` (157,800 rows, 63 columns) from the Kaggle dataset
  `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`, folder
  *Selected dataset for ML and DL*.
- **MITM** and **Fingerprinting** are dropped; **Ransomware** is recoded to **Zero_Day**.
- Identifier and free-text columns (IPs, timestamps, payloads, URLs) are dropped.
