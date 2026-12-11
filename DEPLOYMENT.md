# Deployment and reproducibility (Lab 13)

Text for the paper's *Reproducibility and deployment* subsection, plus the evidence
checklist. Student: Walijah Tariq (232003, BSSE-VII-A).

## Paper subsection (draft)

**Software architecture.** The system has three parts. (1) A Python training pipeline
(`scripts/run_pipeline.py`, `src/`) reproduces the paper on Edge-IIoTset and writes
two files: `results.json` (all scores, settings and the commit they come from) and
`detector.json` (a compact LightGBM attack detector with its preprocessing and
"Unknown attack" threshold). (2) A Flask REST API (`backend/app.py`) loads
`detector.json` and classifies traffic records sent to `POST /api/detect`, returning
Normal, the attack type, or "Unknown attack" as JSON. (3) A TypeScript web page (Vite)
shows the reproduction, the zero-day study and a *Detect attacks* page that sends
records to the API. The page and the API agree on two contracts: the JSON files and
the `/api/detect` request/response format.

**Technologies.** Python 3.12, scikit-learn, XGBoost, LightGBM, imbalanced-learn,
SHAP; Flask 3.1.3, Flask-CORS 6.0.5, gunicorn 23.0.0; TypeScript, Vite, Node.js 22;
nginx 1.27; Docker and Docker Compose; Git, GitHub, GitHub Actions, GitHub Pages.

**Containers.** `compose.yaml` defines three services:

| Service | Image | Port | Notes |
|---|---|---|---|
| `backend` | `backend/Dockerfile` (python:3.12-slim, gunicorn, non-root user) | 5000 | Reads `detector.json` from a read-only mount; health check on `/api/health`; CORS allows only the website origin |
| `frontend` | `frontend/Dockerfile` (two stages: node:22-alpine build, nginx:1.27-alpine serve) | 8080 | API address passed at build time (`VITE_API_URL`); starts after the backend is healthy |
| `pipeline` | root `Dockerfile` (python:3.12-slim + libgomp1 + `requirements.txt`) | — | Optional (`--profile train`); runs the training on the mounted project folder |

`.dockerignore` files keep the virtual environment, `node_modules`, build output and
the dataset out of the build contexts. The browser calls the API at
`localhost:5000`, not at the service name `backend`, because the page runs on the
host, outside the Compose network.

**Repository.** One Git repository holds the code, the compressed dataset
(`data/ML-EdgeIIoT-dataset.csv.gz`, 12.9 MB), the novelty results, the Docker files and
the workflow: https://github.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT

**CI/CD workflow** (`.github/workflows/ci-cd.yml`), on every push to `main`:

1. *test*: 26 Python tests (pipeline on synthetic data, novelty code, Flask API) and
   the TypeScript type-check and build;
2. *train*: the full pipeline on the real dataset; fails if final accuracy < 0.90;
3. *docker*: builds the three images, starts the website and API with Docker Compose,
   and runs `scripts/docker_smoke_test.py`, which checks that the API is healthy, that
   its answers for 39 real test records equal the probabilities computed by
   Python/LightGBM, that CORS allows the website, and that the website serves its files;
4. *deploy*: checks the in-browser detector against Python and publishes the page on
   GitHub Pages (only if all earlier jobs pass).

Pull requests run *test* and build the Docker images.

**What this does and does not show.** A green run shows that the code passes its tests,
that the pipeline reaches the accuracy threshold on the real data, that the images
build and the containers answer correctly on a clean machine, and that the published
page matches that commit. It does not show production readiness: images are not pushed
to a registry, the API is not deployed to a public server (GitHub Pages hosts only the
static page, whose Detect page runs the model in the browser instead), and there is no
authentication or load testing. Model accuracy itself is evidenced by the evaluation
(see NOVELTY.md), not by the CI run.

## Issues met and how they were solved

| Issue | Fix |
|---|---|
| Dataset CSV over GitHub's 100 MB limit | Committed a gzip copy (12.9 MB); the loader reads `.csv` or `.csv.gz` |
| Tests hard-coded paper values, so a config change failed CI | Tests derive expected values from `src/config.py` |
| Federated client missing a class crashed XGBoost | Labels remapped per client; probabilities expanded back to all classes |
| pandas 3 stores text as a string dtype, so the "0"/"0.0" fix skipped text columns | Detect text columns as "not numeric" instead of `object` |
| Docker creates an empty folder when a mounted file does not exist yet | Mount the `frontend/public` folder; the API reports a clear 503 if the model file is missing |
| Browser cannot reach the container name `backend` | The page calls `http://localhost:5000`; CORS allows `http://localhost:8080` |

## Evidence checklist (screenshots to add)

- [ ] `docker compose ps` showing `fl-xai-backend` (healthy) and `fl-xai-frontend` Up
- [ ] http://localhost:8080 *Detect attacks* with **Last API call** open (request + response)
- [ ] http://localhost:5000/api/health
- [ ] Output of `python scripts/docker_smoke_test.py`
- [ ] The GitHub repository page
- [ ] The green GitHub Actions run, including the **Build Docker images** job
- [ ] The published GitHub Pages site
