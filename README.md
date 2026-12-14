# 🛡️ Cyber Fraud Detection System

![CI](https://github.com/Am-berneal/Intelligent-Fraud-Detection-Engine-Using-Behavioral-Transaction-Analysis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![React](https://img.shields.io/badge/react-18-61DAFB)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-16%20passing-brightgreen)

A fraud/cyber-risk scoring system with a Flask + scikit-learn backend and a React frontend — built for the ISB Hackathon. Scores a transaction, explains *why* in plain English, records every HIGH-risk verdict and every model training run in a tamper-evident hash chain, and flags when live traffic looks statistically different from what the model was trained on.

**Stack:** Flask · scikit-learn (RandomForest) · pandas/numpy · React (Vite) · Tailwind CSS · Docker · GitHub Actions CI · pytest

> The CI badge above only turns green once this repo is pushed to GitHub and the workflow has run at least once — see [CI/CD Pipeline](#cicd-pipeline) for what's actually been verified versus what's expected to work.

---

## Contents

- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Technical Architecture](#technical-architecture)
- [Tech Stack](#tech-stack)
- [Highlights](#highlights)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Running the Backend](#running-the-backend)
- [Running the Frontend](#running-the-frontend)
- [Running with Docker](#running-with-docker)
- [CI/CD Pipeline](#cicd-pipeline)
- [Testing](#testing)
- [ML Pipeline & Model Versioning](#ml-pipeline--model-versioning)
- [API Reference](#api-reference)
- [Model Performance](#model-performance)
- [Decisions Worth Reviewing](#decisions-worth-reviewing)
- [Not Verified Yet / Limitations](#not-verified-yet--limitations)
- [Scope](#scope)
- [Troubleshooting](#troubleshooting)
- [Notes](#notes)
- [License](#license)

---

## The Problem

Fraud and account-takeover attempts increasingly combine behavioral signals (unusual amounts, odd hours) with cyber signals (VPN/proxy masking, credential-stuffing-style failed logins, disposable burner emails, brand-new or just-compromised accounts) — but most student/demo fraud-detection projects do two things that don't hold up under scrutiny:

1. **They overclaim.** A model reporting 100% accuracy on fraud detection isn't a good model — it's almost always a sign of data leakage or an unrealistically separable synthetic dataset. This is a well-documented failure mode in the fraud-detection literature (see e.g. [arXiv:2506.02703](https://arxiv.org/abs/2506.02703) on deceptive performance claims), and it's the first thing we found and fixed in our own early version of this project — see [Decisions Worth Reviewing](#decisions-worth-reviewing).
2. **They stop at a number.** A fraud score with no explanation, no audit trail, and no way to tell if the model or its record has been tampered with isn't something a bank, a fintech, or a compliance reviewer could actually act on or trust.

## Our Solution

A fraud/cyber-risk engine that treats *trustworthiness of the system itself* as part of the problem, not an afterthought:

- **Honest metrics.** Cross-validated accuracy/precision/recall/F1/PR-AUC instead of a single optimistic split — see [Model Performance](#model-performance).
- **Explainable verdicts.** Every prediction returns plain-English `flagged_signals` and a `recommended_action`, mirroring the "ingest → score → explain → act" pattern from Google Cloud's published [anti-fraud engine blueprint](https://cloud.google.com/blog/products/ai-machine-learning/101-real-world-gen-ai-use-cases-from-industry-leaders) (#41) and cybersecurity threat-response blueprint (#60), which this project's research drew from directly.
- **Tamper-evident audit trail.** Every HIGH-risk verdict *and* every model training run is recorded in its own SHA-256 hash chain — so both "what the model decided" and "what model made the decision" are independently verifiable after the fact, not just logged and trusted.
- **Self-aware of its own blind spots.** Model drift detection flags when live traffic looks statistically different from training data, and the README documents what's genuinely verified versus what's a known limitation, rather than presenting a finished-looking demo that's quietly untested in places.

## Technical Architecture

```
┌─────────────────────────┐        HTTPS/JSON        ┌──────────────────────────────────┐
│   React Frontend (Vite)  │ ───────────────────────▶ │        Flask API (Code.py)         │
│   "Sentinel Navy" UI     │ ◀─────────────────────── │                                     │
│                          │                           │  ┌───────────────────────────────┐ │
│  ┌────────────────────┐  │                           │  │  ML Pipeline (on startup)        │ │
│  │ Check Transaction   │──┼── POST /predict ────────▶│  │  synth data → 5-fold CV →         │ │
│  │ (FraudCheckForm)    │  │                           │  │  train/test fit → refit on all → │ │
│  └────────────────────┘  │                           │  │  save fraud_model.pkl + models/  │ │
│  ┌────────────────────┐  │                           │  └───────────────────────────────┘ │
│  │ Analytics            │  │                           │  ┌───────────────────────────────┐ │
│  │ (localStorage-based) │  │                           │  │  Inference + Explainability      │ │
│  └────────────────────┘  │                           │  │  RandomForest.predict_proba →    │ │
│  ┌────────────────────┐  │                           │  │  risk_level → flag_signals() →   │ │
│  │ Audit Ledger          │──┼── GET /ledger,           │  │  recommend_action()              │ │
│  │ (fraud + model views) │  │     /model-ledger ───────▶│  └───────────────────────────────┘ │
│  └────────────────────┘  │                           │  ┌───────────────────────────────┐ │
└─────────────────────────┘                           │  │  Drift Check                      │ │
                                                        │  │  z-score vs training feature_stats│ │
                                                        │  └───────────────────────────────┘ │
                                                        │  ┌───────────────────────────────┐ │
                                                        │  │  Hash-Chain Ledgers (SHA-256)      │ │
                                                        │  │  fraud_ledger.json                 │ │
                                                        │  │  model_governance_ledger.json      │ │
                                                        │  └───────────────────────────────┘ │
                                                        └──────────────────────────────────┘
                                                                         │
                                              Dockerized (gunicorn + nginx) ── docker-compose
                                                                         │
                                              GitHub Actions CI: pytest → npm build → docker build
```

**Request flow for a `/predict` call:** the React form posts the 8-feature payload → Flask validates it → the trained `RandomForestClassifier` returns a fraud probability → that maps to a `risk_level` → `flag_signals()` and `recommend_action()` generate the explainability fields → `compute_drift()` checks the request against training-set statistics → if `risk_level == HIGH`, a block is appended to the fraud hash chain → the full response (prediction + explanation + drift check + ledger block) returns to the UI in one round trip.

**Request flow for training (on every backend startup):** synthetic data is generated with deliberate class overlap and label noise → 5-fold stratified cross-validation produces honest metrics → a single train/test split adds a confusion matrix and feature importances → the model refits on the full dataset → it's saved both as the live `fraud_model.pkl` and a timestamped file under `models/` → a block recording that run's hyperparameters, dataset stats, and metrics is appended to the model-governance hash chain.

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| ML model | scikit-learn `RandomForestClassifier` | Interpretable (feature importances), trains in seconds — matters for retrain-on-boot and live demos |
| Data processing | pandas, numpy | Synthetic data generation, feature statistics for drift checks |
| Backend API | Flask + Flask-CORS | Lightweight REST API, CORS enabled for the separately-hosted frontend |
| Production server | gunicorn | Used in the Docker image instead of Flask's dev server |
| Frontend | React 18 + Vite | Fast dev server, component-based UI matching the Stitch design exports |
| Styling | Tailwind CSS (custom "Sentinel Navy" theme) | Exact match to the provided design system (colors, type scale, spacing) |
| Audit trail | Custom SHA-256 hash chains (stdlib `hashlib`) | Tamper-evidence without the cost/complexity of a public blockchain — see [Decisions Worth Reviewing](#decisions-worth-reviewing) |
| Containerization | Docker + Docker Compose | Backend (gunicorn) and frontend (nginx) each get their own image |
| CI/CD | GitHub Actions | Runs pytest, the frontend build, and both Docker image builds on every push/PR — see [CI/CD Pipeline](#cicd-pipeline) |
| Testing | pytest + Flask test client | 16 tests covering the API, drift detection, and ledger tamper-evidence |

---

## Highlights

- **Fraud + cyber-risk scoring** — 8 features (transaction + account/network signals), RandomForest, honestly evaluated with 5-fold cross-validation and PR-AUC (not just accuracy).
- **Explainability layer** — every verdict comes with plain-English `flagged_signals` and a `recommended_action` (Block & review / Require OTP step-up / Approve), not just a number.
- **Dockerized, with a tested production entrypoint** — backend and frontend each have a Dockerfile (+ `docker-compose.yml`); the backend serves via gunicorn, not Flask's dev server, and that exact import-time code path was tested locally (see [Testing](#testing)).
- **Versioned models + a pytest smoke suite** — every training run saves a timestamped model file under `models/` linked into the governance ledger, and 16 automated tests cover the API, drift detection, and ledger tamper-evidence end to end.
- **CI pipeline on every push** — GitHub Actions runs the test suite, the frontend build, and both Docker image builds automatically (`.github/workflows/ci.yml`) — see [CI/CD Pipeline](#cicd-pipeline).
- **Tamper-evident audit ledger (blockchain-style hash chain)** — every HIGH-risk transaction is appended to a local, SHA-256-linked, append-only chain. Edit a past record and its hash breaks — detectably, with a one-click `/ledger/verify`.
- **Model governance ledger** — a second hash chain logs every training run's hyperparameters, dataset stats, and metrics, so a deployed model's provenance is independently verifiable too.
- **Model drift detection** — each `/predict` request is compared against the training distribution (z-score heuristic); `/drift-summary` aggregates how often and which features drift.
- **React dashboard** — dark "Sentinel Navy" UI with three tabs: Check Transaction, Analytics, and Audit Ledger (fraud records + model training views).

## Project Structure

```
.
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions: pytest → npm build → docker build
├── Code.py                      # Model training pipeline + Flask API (backend)
├── requirements.txt              # Python dependencies (incl. gunicorn)
├── requirements-dev.txt          # + pytest, for running tests
├── Dockerfile                    # Backend image (gunicorn)
├── .dockerignore
├── docker-compose.yml             # Wires backend + frontend together
├── Makefile                       # make train / test / docker-up / clean
├── README.md
├── tests/
│   └── test_app.py                # pytest smoke suite (API, drift, ledger tamper-evidence)
├── fraud_model.pkl                 # Trained model the API loads (generated on first run)
├── models/                         # Timestamped model versions (generated on first run)
├── fraud_ledger.json                # Fraud-record hash chain (generated on first run)
├── model_governance_ledger.json      # Model-training hash chain (generated on first run)
└── frontend/                       # React (Vite) UI
    ├── package.json
    ├── index.html
    ├── tailwind.config.cjs
    ├── postcss.config.cjs
    ├── Dockerfile                    # Multi-stage build -> nginx
    ├── nginx.conf
    ├── .dockerignore
    └── src/
        ├── App.jsx                 # Nav + tab layout: Check Transaction / Analytics / Audit Ledger
        ├── main.jsx
        ├── index.css
        ├── components/
        │   ├── FraudCheckForm.jsx   # Transaction + cyber-signal input form
        │   ├── ResultCard.jsx       # Risk result, flagged signals, recommended action
        │   ├── Dashboard.jsx        # Session analytics dashboard
        │   ├── Ledger.jsx           # Audit ledger: fraud records + model training chains
        │   └── Toggle.jsx           # Reusable toggle switch
        └── lib/
            ├── api.js               # Calls the Flask API (predict, ledger, model-ledger)
            └── history.js           # Tracks checks in localStorage for the dashboard
```

## How It Works

1. **Synthetic data generation** — `Code.py` builds a synthetic dataset of normal and fraudulent transactions across 8 features: `amount`, `is_night`, `new_device`, `vpn`, `failed_login_attempts`, `account_age_days`, `ip_risk_score`, `email_is_disposable` — with deliberate distribution overlap and 4% label noise (see [Decisions Worth Reviewing](#decisions-worth-reviewing) for why).
2. **Model training** — a `RandomForestClassifier` (`max_depth=8, min_samples_leaf=5`) is evaluated two ways: 5-fold stratified cross-validation (accuracy/precision/recall/F1/PR-AUC, mean ± std) and a single held-out test split (same metrics + confusion matrix + feature importance). The final model is refit on the full dataset and pickled to `fraud_model.pkl`. Training-set feature statistics are captured for drift checks, and a governance-ledger block logs the run.
3. **Flask API** scores transactions, explains verdicts, records HIGH-risk ones and training runs to their respective hash chains, and checks each request for drift — see [API Reference](#api-reference) for the full endpoint list.
4. **React frontend** — dark-themed three-tab UI (Sentinel Navy design system, from the Stitch mockups):
   - **Check Transaction** — form posts to `/predict`, shows the risk score, flagged signals, and recommended action
   - **Analytics** — a dashboard (transactions checked, fraud rate, risk distribution, recent checks) computed from real checks run this session, stored in the browser's `localStorage` — no fabricated numbers
   - **Audit Ledger** — toggles between the fraud-record chain and the model-training chain, each block showing its data, hash, and previous-hash, plus a live "Verify integrity" check

## Quick Start

```bash
# 1. backend
pip install -r requirements.txt
python Code.py            # trains the model, starts the API at :5000

# 2. frontend (separate terminal)
cd frontend
npm install
npm run dev                # opens the UI at :5173
```

## Running the Backend

```bash
python Code.py
```

Trains the model (printing cross-validation/test metrics and ledger status to the console) and starts the API at `http://127.0.0.1:5000`. The model, fraud ledger, and governance ledger are (re)created fresh each run — delete `fraud_model.pkl`, `fraud_ledger.json`, or `model_governance_ledger.json` if you want to reset them independently.

## Running the Frontend

```bash
cd frontend
npm run dev
```

Opens the UI at `http://localhost:5173`. Defaults to calling the API at `http://127.0.0.1:5000` — change the "API base URL" field if your backend runs elsewhere. CORS is enabled on the Flask side (`flask-cors`).

To build static files for deployment: `npm run build` (outputs to `frontend/dist/`).

## Running with Docker

```bash
docker compose up --build
```

Builds and starts both containers: the API at `http://localhost:5000` (gunicorn, 1 worker) and the UI at `http://localhost:5173` (nginx serving the Vite build). The frontend waits for the backend's health check to pass before starting.

What this actually is, scoped honestly:

- **Backend image**: `python Code.py`'s pipeline (data generation → train → evaluate → save → log to governance ledger) runs **at container start**, via `initialize_app()` at module import time — the same code path whether gunicorn imports `Code.py` or you run it directly. This was tested locally with `gunicorn --bind 0.0.0.0:5001 Code:app` (outside Docker, since this sandbox's network couldn't reach Docker Hub to pull base images) and confirmed the model trains, both ledgers initialize, and `/health`/`/predict` respond correctly under gunicorn specifically — the part of the Docker setup that could plausibly break and silently wasn't just assumed to work.
- **Single gunicorn worker, deliberately.** The fraud ledger, model-governance ledger, and drift log are plain Python globals (`ledger_chain`, `model_ledger_chain`, `drift_log`) — not process-safe across multiple worker processes. Scaling to multiple workers would need these moved to a shared store (SQLite/Redis/a real DB) first; that's listed under [Not Verified Yet / Limitations](#not-verified-yet--limitations), not silently glossed over.
- **Fresh state every container start.** Nothing from `models/`, `fraud_model.pkl`, or either ledger is copied into the image (see `.dockerignore`) — each container boot retrains from scratch and starts new ledgers, consistent with how local `python Code.py` already behaves.
- **Couldn't be build-tested end-to-end in this environment** (Docker Hub unreachable from the sandbox that wrote this). The `docker-compose.yml` was validated with `docker compose config` (schema/structure check) and the Dockerfiles reviewed line by line, but a full `docker compose up --build` has not actually been run here — please verify that step on your machine before relying on it for a live demo.

## CI/CD Pipeline

`.github/workflows/ci.yml` runs automatically on every push and pull request, as three jobs:

```
backend-test  ──┐
                ├──▶  docker-build  (depends on both passing first)
frontend-build ─┘
```

1. **`backend-test`** — installs `requirements-dev.txt`, runs the full `pytest tests/ -v` suite (16 tests: API, drift detection, ledger tamper-evidence).
2. **`frontend-build`** — installs `frontend/`'s npm dependencies and runs `npm run build`, catching any build-breaking error (bad import, Tailwind config issue, etc.) before it reaches a demo.
3. **`docker-build`** — only runs if both of the above pass; builds both the backend and frontend Docker images using `docker/build-push-action` (`push: false`, so it validates the build without publishing anywhere).

**Scoped honestly:** this repository hasn't been pushed to GitHub from this environment, so the workflow has not actually been observed running on GitHub's infrastructure — it was validated by parsing the YAML (`python -m yaml`) and by reasoning through each action's documented inputs, not by watching a green check mark. GitHub's runners *do* have normal internet access (unlike the sandbox this was built in), so the Docker-build job that couldn't be tested locally should work there — but "should" isn't "verified," and that distinction is worth knowing before you point a judge at the Actions tab. Push to GitHub and check the Actions tab once to confirm before relying on it live.

What it deliberately doesn't do: deploy anywhere (no CD step pushing images to a registry or a server), run on a schedule, or gate branch protection rules — those are natural next steps for a real deployment, not this hackathon submission's scope.

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
# or: make test
```

16 tests in `tests/test_app.py`, run against a real Flask test client (which trains a real model — `tests/` isn't mocked):

- API shape and status codes for `/`, `/health`, `/predict` (happy paths + validation errors)
- Drift detection: a typical request is *not* flagged, a deliberately extreme one (₹99,99,999 amount, 50 failed logins) *is* flagged
- Both audit ledgers: a HIGH-risk prediction lands a block, `/ledger/verify` and `/model-ledger/verify` report clean chains
- Hash-chain tamper-evidence tested directly (not just through the API): a hand-edited block is caught by `verify_chain()`

Writing this suite caught a real bug: `/predict` with a missing/malformed JSON body returned a `500` instead of a `400` (Flask's `request.get_json()` raised before reaching our own validation). Fixed with `get_json(silent=True)` — the kind of edge case manual `curl` testing throughout this project had never exercised.

## ML Pipeline & Model Versioning

`train_fraud_model()` in `Code.py` is a single linear pipeline, run at every startup:

```
generate synthetic data → stratified k-fold CV (honest metrics)
  → train/test split fit → evaluate (confusion matrix, feature importance)
  → refit on full data → save fraud_model.pkl + models/fraud_model_<version>.pkl
  → log training run to the model-governance hash chain
```

Each run gets a version id (`v<YYYYMMDD>-<HHMMSS>`), saved as a separate file under `models/` alongside the live `fraud_model.pkl` the API actually loads. The governance-ledger block for that run (see `GET /model-ledger`) records the version id and file path alongside its hyperparameters and metrics — so a given model file's provenance (what data, what settings, what scores) is traceable and independently hash-verifiable, not just "trust the pickle."

This is a straight-line pipeline, not a DAG/orchestrated one (no Airflow/Kubeflow) — appropriate for a single-model, single-dataset hackathon project; see [Scope](#scope) for what a heavier pipeline tool would add and why it wasn't needed here.

## API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Health/status message |
| `/health` | GET | Reports whether the model is loaded |
| `/predict` | POST | Score a transaction — returns prediction, risk level, explanation, ledger block (if HIGH), drift check |
| `/ledger` | GET | Full fraud-record hash chain |
| `/ledger/verify` | GET | Recomputes every block's hash, reports tampering if any |
| `/model-ledger` | GET | Full model-training hash chain |
| `/model-ledger/verify` | GET | Same integrity check, for the training ledger |
| `/drift-summary` | GET | Aggregated drift stats across recent `/predict` requests |

### `POST /predict`

**Request body:**
```json
{
  "amount": 42000,
  "is_night": 1,
  "new_device": 1,
  "vpn": 1,
  "failed_login_attempts": 5,
  "account_age_days": 10,
  "ip_risk_score": 85,
  "email_is_disposable": 1
}
```

**Response:**
```json
{
  "status": "success",
  "transaction": { "...": "..." },
  "fraud_prediction": 1,
  "prediction_result": "FRAUD",
  "fraud_probability": 0.9631,
  "fraud_percentage": 96.31,
  "risk_level": "HIGH",
  "flagged_signals": [
    "Elevated transaction amount",
    "Night-time activity",
    "Unrecognized device",
    "VPN / network masking detected",
    "Multiple recent failed login attempts",
    "Newly created or recently compromised account",
    "High-risk IP reputation score",
    "Disposable / throwaway email address"
  ],
  "recommended_action": "Block & review",
  "ledger_block": { "...": "present only when risk_level is HIGH — the fraud-record block just appended" },
  "drift_check": {
    "checked": true,
    "is_drifting": false,
    "drifted_features": [],
    "max_z_score": 0.66
  }
}
```

`risk_level` is `HIGH` (probability ≥ 0.80), `MEDIUM` (≥ 0.50), or `LOW` (below 0.50). `recommended_action` maps HIGH → "Block & review", MEDIUM → "Require OTP step-up", LOW → "Approve transaction".

### `GET /drift-summary`

Aggregates `drift_check` results across recent requests (in-memory, capped at the last 200): total requests tracked, how many were flagged, which feature drifts most often, and the 20 most recent checks. See [Decisions Worth Reviewing](#decisions-worth-reviewing) for why this is a z-score heuristic, not a statistically rigorous drift test.

### Audit ledger endpoints

- `GET /ledger` / `GET /ledger/verify` — the tamper-evident hash chain of HIGH-risk transactions, and an integrity check that recomputes every block's hash.
- `GET /model-ledger` / `GET /model-ledger/verify` — the same mechanism applied to model training events (hyperparameters, dataset size, CV metrics), so every deployed model's provenance is independently verifiable too.

## Model Performance

Reported from 5-fold stratified cross-validation on ~2,360 synthetic transactions (~18% fraud rate):

| Metric | Value |
|---|---|
| Accuracy | ~92% |
| Precision | ~90% |
| Recall | ~62–67% |
| F1 | ~73–78% |
| PR-AUC (average precision) | ~79–83% |

PR-AUC is reported alongside accuracy because accuracy alone is misleading on an imbalanced dataset — a model that always predicts "normal" would still score ~82% accuracy here while catching zero fraud.

## Decisions Worth Reviewing

- **Synthetic data, not a real dataset.** No real transaction data was available for this hackathon, so `Code.py` generates synthetic normal/fraud distributions with deliberate overlap and 4% label noise. This was a direct fix after we noticed the model was hitting 100% accuracy/precision/recall on an earlier version of the generator — a known red flag for data leakage, not a sign of a good model (see e.g. arXiv:2506.02703 on deceptive performance claims in fraud-detection literature). The current ~92% accuracy / ~80% PR-AUC is a more honest, defensible result, though it's still synthetic.
- **RandomForest over a simpler or deep-learning model.** Chosen for interpretability (feature importances) and because it trains in seconds on this dataset size, which matters for a live demo and for retraining-on-boot.
- **Rule-based `flagged_signals`, not a second ML model.** The explainability layer is threshold-based, not learned — a deliberate scope choice to keep the system auditable and fast to build, mirroring the "ingest → score → explain → act" pattern from the anti-fraud blueprint we referenced, rather than building a separate explainability model.
- **Regularized the forest (`max_depth=8, min_samples_leaf=5`)** specifically to reduce overfitting risk, at some cost to raw training-set fit.
- **Hash-chain ledger instead of a public blockchain.** Both the fraud-record ledger and the model-governance ledger are local, append-only hash chains (SHA-256, each block linking to the previous one's hash) — they give tamper-evidence and independent verifiability, which was the actual goal, without the complexity or cost of a public/distributed network a hackathon timeline doesn't need.
- **Drift check scoped to a cheap heuristic, built and proven in one pass.** Rather than leaving "model drift" as an unverified gap, we added the simplest thing that's actually demonstrable: training-set z-score distance per request. We explicitly tested it two ways before considering it done — a normal request (max z-score 0.66, correctly not flagged) and a deliberately extreme request (amount ₹9,999,999, z-score 4813, correctly flagged on 4 features) — so the feature is proven to trigger, not just assumed to work.
- **Single gunicorn worker in the Docker image, not auto-scaled.** The ledgers and drift log are in-process Python globals; multiple workers would each have their own copy, silently fragmenting the audit trail. One worker is the honest choice given that, not an oversight — see [Running with Docker](#running-with-docker).
- **A straight-line training pipeline, not Airflow/Kubeflow/MLflow.** `train_fraud_model()` is one linear function (gen data → CV → fit → save → log). For a single model on one synthetic dataset, a DAG orchestrator would add operational overhead with no real benefit yet — it becomes worth it once there are multiple data sources, scheduled retraining, or multiple models to compare, none of which apply here.
- **Model versioning is file-based, not a registry.** Each run saves `models/fraud_model_<version>.pkl` and links the version id into the governance ledger — enough for traceability and to answer "which run produced this file," without standing up MLflow's model registry for a single-model hackathon project.

## Not Verified Yet / Limitations

- **Not validated against real-world transaction data.** All metrics above are on synthetic data; real fraud data has different, harder-to-model patterns (concept drift, adversarial adaptation, class rarity far below 18%).
- **No live threat-intel feed.** `ip_risk_score` and `email_is_disposable` are user-supplied/simulated inputs in this demo, not pulled from a real IP reputation or disposable-email API.
- **No persistence layer for the dashboard.** The Analytics dashboard is session-local (`localStorage`); there's no database, so history doesn't survive a browser data clear and isn't shared across devices/users. (The audit ledgers *are* persisted — to local JSON files — but still single-machine, not a shared database.)
- **No authentication on the API.** `/predict` and the ledger endpoints are open; a production deployment would need auth, rate limiting, and input sanitization hardening beyond the current range checks.
- **Single-model, single-snapshot evaluation.** We did not compare against a second model family (e.g. gradient boosting) — RandomForest was not benchmarked against alternatives, just chosen for the reasons above.
- **Drift detection is a heuristic, not a statistically rigorous test.** It compares each request's feature values against the training distribution's mean/std (z-score > 3 = flagged). This is deliberately lightweight — no PSI, no KL-divergence, no sequential hypothesis testing — and should not be read as a production-grade drift monitor.
- **Ledgers are local JSON files, not a distributed ledger.** Tamper-evidence works (hash recomputation detects edits), but there's no replication — if the file itself is deleted, the history is gone. A real deployment would want the chain mirrored or anchored elsewhere.
- **`docker compose up --build` has not been run end-to-end in the environment that wrote this.** Docker Hub was unreachable from that sandbox (network allowlist), so the Dockerfiles/compose config were validated by schema-checking (`docker compose config`) and by testing the risky part directly — running `Code.py` under gunicorn locally, outside Docker — but not by an actual full image build. Please run it once on your machine before a live demo to confirm.

## Scope

**In scope for this submission:** synthetic-data fraud/cyber-risk scoring with honest (cross-validated) metrics, an explainability layer, a tamper-evident audit ledger for both fraud records and model provenance, lightweight drift detection, a polished three-tab React UI, Docker images for both services, versioned model artifacts, an automated pytest suite, and a GitHub Actions CI pipeline (test → build → Docker-build) — all demonstrable end-to-end locally, with the CI workflow validated by syntax, not yet by a live GitHub run (see [CI/CD Pipeline](#cicd-pipeline)).

**Out of scope:** real transaction data integration, live threat-intel feeds, a persistent shared database, authentication, production hardening (rate limiting, input sanitization beyond basic range checks, a distributed/replicated ledger), multi-worker/horizontally-scaled serving, a DAG-based pipeline orchestrator (Airflow/Kubeflow), a real model registry (MLflow), continuous **deployment** (the CI pipeline tests and builds, but does not push images anywhere or deploy), and monitoring/alerting (Prometheus/Grafana). These are the natural next steps for a production system, not gaps we missed.

## Troubleshooting

- **`npm run dev` fails with `Cannot find module 'tailwindcss'`** — your local `node_modules` predates the Tailwind setup. Run `npm install` again inside `frontend/`.
- **Frontend can't reach the API / CORS error** — make sure `python Code.py` (or the backend container) is running first, and that the "API base URL" field in the UI matches where it's listening (default `http://127.0.0.1:5000`).
- **Icons show as raw text (e.g. "sh" instead of a shield icon)** — the Material Symbols font failed to load, usually a network/firewall issue blocking `fonts.googleapis.com`. Check your internet connection; this is unrelated to the app's own code.
- **`docker compose build` fails to pull a base image** — check your network/VPN can reach Docker Hub (`registry-1.docker.io`). This exact failure is what blocked a full build-test in the environment this was built in.
- **`pytest` fails with `ModuleNotFoundError: No module named 'Code'`** — run it from the project root (`pytest tests/ -v`), not from inside `tests/`; `tests/test_app.py` adds the root to `sys.path` itself, but only when pytest's rootdir resolution finds it correctly.

## Notes

- The model, both ledgers, and feature-drift statistics all reset fresh every time `Code.py` is run (synthetic data, so this is fast and deterministic via `random_state=42`). Each run also saves a new versioned file under `models/` — old versions aren't deleted automatically.
- `is_night`, `new_device`, `vpn`, and `email_is_disposable` must each be `0` or `1`. `ip_risk_score` is `0`–`100`.
- `make clean` removes all generated artifacts (`fraud_model.pkl`, both ledger JSON files, `models/`) to start completely fresh.

## License

MIT — see [LICENSE](LICENSE). Built for the ISB Hackathon; the synthetic dataset, model, and ledgers are demo artifacts, not production financial infrastructure.
