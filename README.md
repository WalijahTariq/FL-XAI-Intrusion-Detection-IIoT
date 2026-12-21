# FL-XAI IIoT Intrusion Detection: Research, DevOps & Cloud Deployment

**Student:** Walijah Tariq · 232003 · BSSE-VII-A · DevOps Lab, Semester VII (Fall 2026)

A reproduction and leak-free re-evaluation of a published IIoT intrusion-detection paper,
turned into a multi-technology platform: a **Next.js** interface, a **PHP** REST API and a
**Python** ML inference service, orchestrated with **Docker Compose**, tested by
**decoupled and combined GitHub Actions pipelines**, deployed on **AWS EC2** and configured
with **Ansible**. The research is written up as an IEEE-format journal manuscript in `paper/`.

| | |
|---|---|
| Repository | https://github.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT |
| Research results site (GitHub Pages) | https://walijahtariq.github.io/FL-XAI-Intrusion-Detection-IIoT/ |
| Live platform (AWS EC2) | http://3.107.36.131/ (PHP API: http://3.107.36.131:8000/api/health) |
| Manuscript | [paper/Journal_Manuscript.pdf](paper/Journal_Manuscript.pdf) |

---

## 1. Research contribution & dataset

**Title.** *Evaluation Leaks and Unseen-Attack Detection in a Federated, Explainable IIoT
Intrusion Detector: A Reproducibility Study on Edge-IIoTset.*

**Baseline paper.** A. R. Akand, M. M. H. B. Nipu, I. Das, G. Ali, A. Hossain and F. S. Faisal,
"A Federated and Explainable Machine Learning Framework for Robust Intrusion Detection and
Network Security Enhancement in Industrial Internet of Things (IIoT) Environments,"
*Proc. IEEE ICECTE 2026*, Rajshahi, Bangladesh, Jan. 2026. (PDF in `docs/`.)

**Problem.** The paper reports 93.71% accuracy with a soft-voting XGBoost + LightGBM hybrid,
SHAP explanations and simulated federated learning, and claims it "improves in zero-day
detection". It never tests an attack that is absent from training, and its evaluation has
two leaks.

**Novel contribution** (details in [NOVELTY.md](NOVELTY.md) and the paper):
1. **Two evaluation leaks found and measured:** SMOTE before the train/test split (50.8% of
   test rows are synthetic) and a `"0"`/`"0.0"` serialization artifact that lets text features
   reveal the label. Removing both: accuracy **94.50% → 92.95%**, macro-F1 **94.58% → 92.03%**
   (3 seeds).
2. **True zero-day test** (leave-one-attack-out, 12 attacks × 3 seeds): the paper's model
   calls **2.06%** of never-seen attacks "Normal" and gives every other one a wrong known label.
3. **"Unknown attack" answer:** six detectors compared; a confidence gate keeping 95% of known
   traffic flags about one third of unseen attacks and halves missed attacks to **0.98%**,
   with false alarms on normal traffic about unchanged (2.18% → 2.27%).

**Dataset.** Edge-IIoTset ML file (Ferrag *et al.*, IEEE Access 2022): 157,800 rows ×
63 columns, committed as `dataset/ML-EdgeIIoT-dataset.csv.gz` (12.9 MB). After cleaning:
155,585 rows, 13 classes (Normal + 12 attacks), 45 features.
Column meanings: [dataset/DATA_DICTIONARY.md](dataset/DATA_DICTIONARY.md);
preprocessing: `src/preprocessing.py`, `python dataset/preprocess.py`.

**Results (reproduction, paper protocol, seed 42):**

| Model | Accuracy | Weighted F1 | Paper (accuracy) |
|---|---|---|---|
| Random Forest | 92.99% | 93.02% | 81.38% |
| CatBoost | 93.41% | 93.49% | 88.49% |
| XGBoost | 94.50% | 94.57% | 89.76% |
| LightGBM | 94.56% | 94.64% | 89.13% |
| **Hybrid XGB-LGBM (calibrated)** | **94.61%** | **94.69%** | **93.71%** |
| Federated, 4 clients | 93.65% | 93.70% | — |

Deployed detector (compact LightGBM, leak-free): **92.97%** accuracy on 31,117 real test
records, 4.88% of known traffic sent to "Unknown attack".

---

## 2. Multi-technology architecture

```
 Browser
   │  http://<host>:3000 (laptop)  /  http://<EC2-IP>/ (AWS)
   ▼
 ┌────────────────────────────┐   REST + JSON, Bearer token     ┌──────────────────────────────┐
 │ frontend  (Next.js 15)     │ ──────────────────────────────▶ │ backend-php  (PHP 8.3,Apache)│ :8000
 │ static export, nginx  :80  │ ◀────────────── CORS: only the  │ users, sessions, catalog,    │
 └────────────────────────────┘                 frontend origin │ detections ── SQLite volume  │
                                                                 └──────────────┬───────────────┘
                                         Docker bridge network "fl-xai-net"     │ HTTP (internal)
                                                                 ┌──────────────▼───────────────┐
 ansible (profile ops) ── docker exec ──▶ every container       │ ml-service (Python, Flask)   │
 pipeline (profile train) ─▶ artifacts/results.json,            │ LightGBM detector from       │
                              artifacts/detector.json ─────────▶ │ artifacts/detector.json      │
                                                                 └──────────────────────────────┘
```

**How the parts talk:**
1. The **Next.js** UI calls the **PHP API** (address from `NEXT_PUBLIC_API_URL`, built in from `.env`).
2. **PHP** checks the login token, validates the input and forwards detection requests to the
   **Python ML service** at `http://ml-service:5000` over the Docker network (not published).
3. The ML service returns Normal / attack type / Unknown attack with class probabilities;
   PHP saves the result for the user in SQLite and returns it.

**PHP API endpoints** (`backend-php/src/App.php`):

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/api/health` | | PHP, database and ML-service status |
| POST | `/api/auth/register` | | `{name, email, password}` → `{user, token}` |
| POST | `/api/auth/login` | | `{email, password}` → `{user, token}` |
| GET | `/api/auth/me` · POST `/api/auth/logout` | ✓ | Current user · end session |
| GET | `/api/catalog` · `/api/catalog/{id}` | | 13 traffic classes · one class with example records |
| GET | `/api/samples` · `/api/samples/{id}` | | Example records · one record with all 45 values |
| GET | `/api/model` · `/api/metrics` | | Detector models · research results |
| POST | `/api/detections` | ✓ | `{sample_id \| record, model}` → saved result |
| GET | `/api/detections` · `/api/detections/{id}` | ✓ | My results · one result with ranking and input |

**Repository layout**

```
backend-php/      PHP API (Composer, PHPUnit, PHPStan, Dockerfile, .dockerignore)
ml-service/       Python Flask inference microservice (Dockerfile)
frontend/         Next.js UI (ESLint, Vitest, Dockerfile, .dockerignore)
dataset/          Edge-IIoTset (.csv.gz) + data dictionary + preprocessing script
artifacts/        Trained model files used by the stack (results.json, detector.json)
ansible/          inventory.ini + install_monitoring.yml (+ runner Dockerfile)
deploy/           ec2_setup.sh (AWS EC2 setup and deploy)
paper/            LaTeX manuscript (.tex, .bib, figures) + Journal_Manuscript.pdf
src/, scripts/    Research pipeline (training, evaluation, SHAP, federated)
experiments/      Novelty experiments (zero-day study) and their results
results-site/     Research results website (GitHub Pages)
tests/            Python tests + tests/e2e (API and browser end-to-end tests)
.github/workflows backend-ci.yml · frontend-ci.yml · integration-e2e.yml · research-pipeline.yml
compose.yaml      Docker Compose for the whole platform
.env.example      Documented environment variables (no secrets)
```

---

## 3. Local & Docker Compose guide

### With Docker (recommended)

Needs Docker Desktop running ("Engine running").

```bash
cp .env.example .env            # Windows PowerShell: copy .env.example .env
docker compose up -d --build    # build and start frontend, PHP API and ML service
docker compose ps               # all three "Up (healthy)"
```

- Website: http://localhost:3000 → **Register**, then **Detect**
- PHP API: http://localhost:8000/api/health
- Stop: `docker compose down` (add `-v` to also delete the user database)

**Environment variables** (`.env`, read by `compose.yaml`):

| Variable | Default | Meaning |
|---|---|---|
| `APP_VERSION` | `1.0.0` | Image tag (`fl-xai-<service>:1.0.0`; CI also tags `:latest`) |
| `FRONTEND_PORT` / `BACKEND_PORT` | `3000` / `8000` | Host ports (EC2 uses 80 / 8000) |
| `PUBLIC_API_URL` | `http://localhost:8000` | PHP API address as the browser sees it |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Website addresses allowed to call the API |
| `TOKEN_TTL_SECONDS` | `86400` | Login lifetime |

Images: `fl-xai-frontend`, `fl-xai-backend-php`, `fl-xai-ml-service` (plus `fl-xai-ansible`,
`fl-xai-pipeline` for the optional profiles). Tag a release as latest:
`docker tag fl-xai-backend-php:1.0.0 fl-xai-backend-php:latest` (CI does this for all three).

**Optional profiles**

```bash
docker compose --profile ops run --rm ansible       # Ansible playbook on all containers (section 5)
docker compose --profile train run --rm pipeline    # retrain all models (~20 min), updates artifacts/
```

### Without Docker (development)

```bash
# Python research pipeline + ML service
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest                                     # 27 tests
python ml-service/app.py                             # ML service on :5000

# PHP API (needs PHP 8.2+ with pdo_sqlite and curl, and Composer)
cd backend-php && composer install && composer test  # 16 PHPUnit tests
php -S localhost:8000 -t public public/index.php

# Next.js UI
cd frontend && npm ci && npm run dev                 # http://localhost:3000

# End-to-end tests against the running stack
python tests/e2e/e2e_api_test.py                     # 30 checks
```

Retrain and refresh the model files: `python scripts/run_pipeline.py` (writes `artifacts/`).
Novelty experiments: `python experiments/zero_day.py` (~100 min).

---

## 4. Decoupled & combined CI/CD

**Branching:** `main` (release, deploys), `develop` (integration), `feature/*` (work).
Feature branches are merged into `develop` by pull request, then `develop` into `main`.

| Workflow | Runs when | Steps |
|---|---|---|
| [`backend-ci.yml`](.github/workflows/backend-ci.yml) | `backend-php/**` changes | setup-php 8.3 → `composer install` → `php -l` → PHPStan level 6 → PHPUnit (16 tests) → archive build + JUnit report |
| [`frontend-ci.yml`](.github/workflows/frontend-ci.yml) | `frontend/**` changes | Node 22 → `npm ci` → ESLint → TypeScript → Vitest (9 tests) → `next build` → archive bundle |
| [`integration-e2e.yml`](.github/workflows/integration-e2e.yml) | every push / PR | `docker compose up -d --build --wait` → 30 API E2E checks → Playwright UI flow → tag images `:latest` → **deploy to EC2 only if all passed** (main) |
| [`research-pipeline.yml`](.github/workflows/research-pipeline.yml) | research code / data changes | 27 Python tests → full training (fails below 90% accuracy) → results site on GitHub Pages |

**Failure isolation:** backend and frontend workflows are path-filtered and separate, so a
broken PHP test fails only *Backend CI*; *Frontend CI* is neither run nor marked by it.

**E2E coverage** (`tests/e2e/e2e_api_test.py`, `tests/e2e/ui_flow.mjs`): health of all
services, every frontend page, register/login/logout, duplicate and wrong-password errors,
catalog list and details, example records, detection of all 39 example records with
probabilities through PHP equal to Python/LightGBM, the zero-day demo model, typed records,
input validation, results history and details, per-user privacy, CORS allow/deny, research
metrics, and a browser run of register → detect → history. Screenshots are uploaded as the
`e2e-screenshots` artifact.

**Evidence (green runs):**

| Backend CI | Frontend CI | Integration & E2E |
|---|---|---|
| ![](docs/screenshots/backend-ci.png) | ![](docs/screenshots/frontend-ci.png) | ![](docs/screenshots/integration-e2e.png) |

*(Add the screenshots to `docs/screenshots/` after the runs are green.)*

---

## 5. AWS EC2 & Ansible proof-of-work

### Deploy on EC2

1. **Launch instance** (AWS Console → EC2 → Launch instance): Ubuntu Server 24.04 LTS,
   `t3.small` (or free-tier `t2.micro`/`t3.micro`; the script adds swap), 20 GB disk,
   create a key pair (`.pem`), and a security group with the rules below.
2. **Security group (inbound, least privilege):**

   | Type | Port | Source | Why |
   |---|---|---|---|
   | SSH | 22 | My IP | Administration only |
   | HTTP | 80 | 0.0.0.0/0 | Website (Next.js) |
   | HTTPS | 443 | 0.0.0.0/0 | Reserved for TLS |
   | Custom TCP | 8000 | 0.0.0.0/0 | PHP REST API (called by the browser) |

   The ML service has no published port.
3. **Connect and deploy** (from your laptop):
   ```bash
   ssh -i your-key.pem ubuntu@<EC2-PUBLIC-IP>
   curl -fsSL https://raw.githubusercontent.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT/main/deploy/ec2_setup.sh | bash
   ```
   The script installs Docker Engine + Compose plugin, adds swap, clones the repo, writes
   `.env` for the instance's public IP (website on port 80, API on 8000) and runs
   `docker compose up -d --build`.
4. **Verify from any computer:** `http://<EC2-PUBLIC-IP>/` and
   `http://<EC2-PUBLIC-IP>:8000/api/health`.
5. **Measure for the paper:** `python scripts/measure_latency.py --api http://<EC2-PUBLIC-IP>:8000 --web http://<EC2-PUBLIC-IP> -n 50`
6. **Automatic deploys (optional):** in GitHub → Settings → Secrets and variables → Actions,
   add `EC2_HOST` (public IP), `EC2_USER` (`ubuntu`) and `EC2_SSH_KEY` (contents of the
   `.pem`). Every push to `main` that passes E2E then redeploys.

| Instance | Region | Type | vCPU / RAM | OS | Public IP |
|---|---|---|---|---|---|
| i-0eecefeacc3e9d123 (fl-xai-ids-server) | ap-southeast-2 (Sydney) | t3.micro | 2 vCPU / 1 GiB | Ubuntu 24.04 | 3.107.36.131 |

Measured from Islamabad (median / p95 ms, n=50): website 385.3 / 411.4, API health 388.6 / 419.4, catalog 389.1 / 404.6, detection 403.9 / 517.9. Almost all of this is network distance to Sydney.

Evidence: `docs/screenshots/ec2-instance.png`, `ec2-security-group.png`, `ec2-live-site.png`.

### Ansible

`ansible/inventory.ini` lists the three running containers and reaches them with the
`community.docker.docker` connection plugin (no SSH inside containers).
`ansible/install_monitoring.yml` detects each container's package manager (Alpine `apk`
or Debian `apt`), installs **curl, htop and net-tools** only where missing, and verifies
them. It is idempotent: the second run reports `changed=0`.

```bash
docker compose up -d                                 # stack must be running
docker compose --profile ops run --rm ansible        # first run installs what is missing
docker compose --profile ops run --rm ansible        # second run: changed=0
```

Ansible runs in its own container (Python + ansible-core + community.docker + Docker CLI,
using the host's Docker socket), so the same command works on Windows, Linux and EC2.

Evidence: `docs/screenshots/ansible-run.png` (paste the `PLAY RECAP` output here).

---

## 6. Research manuscript & citation

- **PDF:** [paper/Journal_Manuscript.pdf](paper/Journal_Manuscript.pdf) · **LaTeX source:** [paper/](paper/) (Overleaf: upload the folder as a zip)
- **Template / target journal:** IEEE journal template (IEEEtran `[journal]`), prepared for
  *IEEE Internet of Things Journal* (IEEE, ISSN 2327-4662).
- Section VI, *System Architecture, DevOps Pipeline & Reproducibility*, describes this
  repository: architecture, Docker Compose, the pipelines, the EC2 deployment and Ansible.

```bibtex
@unpublished{tariq2026leaks,
  author = {Tariq, Walijah},
  title  = {Evaluation Leaks and Unseen-Attack Detection in a Federated, Explainable
            IIoT Intrusion Detector: A Reproducibility Study on Edge-IIoTset},
  note   = {Manuscript prepared for IEEE Internet of Things Journal},
  year   = {2026}
}
```

---

The ML code in `src/` and the notebook are based on
[fahadsid1770/FL-XAI-Intrusion-Detection-IIoT](https://github.com/fahadsid1770/FL-XAI-Intrusion-Detection-IIoT).
