# loan-risk-platform

A production-style ML/MLOps system predicting loan default risk on Lending Club data (2007–2018Q2), built end-to-end: data pipeline → experiment tracking → model tuning → explainability → serving API → frontend → containerized deployment.

This is a portfolio project designed to demonstrate **ML engineering depth**, not just modeling — every design decision below is one I can defend and extend in an interview.

**Live demo:** `https://loan-risk-platform-one.vercel.app`
**API docs:** `https://loan-risk-platform-lsks.onrender.com/docs`

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [ML Lifecycle](#ml-lifecycle)
- [Key Design Decisions](#key-design-decisions)
- [API Usage](#api-usage)
- [Running Locally](#running-locally)
- [Testing](#testing)
- [Deployment](#deployment)
- [Known Limitations & Next Steps](#known-limitations--next-steps)

---

## Architecture Overview

### End-to-end system

```mermaid
flowchart LR
    subgraph Data["Data Pipeline"]
        A[Raw Lending Club CSV] --> B[Validation]
        B --> C[Feature Engineering]
        C --> D[Time-based Split]
        D --> E[Preprocessing<br/>ColumnTransformer]
    end

    subgraph Training["Training & Tracking"]
        E --> F[Baseline Training<br/>LR / RF / XGBoost / MLP]
        F --> G[MLflow Tracking]
        F --> H[SHAP Pruning<br/>131 → 116 features]
        H --> I[Optuna Tuning<br/>XGBoost]
        I --> J[MLflow Model Registry]
    end

    subgraph Serving["Inference Service"]
        J --> K[FastAPI]
        K --> L[Rate Limiting<br/>slowapi]
        K --> M[Preprocessor +<br/>Feature Selection]
        M --> N[XGBoost Inference]
    end

    subgraph Client["Client"]
        O[React Frontend] -->|POST /predict| K
        K -->|JSON response| O
    end

    style Data fill:#F7F5F0,stroke:#8A8F98
    style Training fill:#F7F5F0,stroke:#8A8F98
    style Serving fill:#F7F5F0,stroke:#8A8F98
    style Client fill:#F7F5F0,stroke:#8A8F98
```

### Inference request flow (the part that had real bugs — see [Key Design Decisions](#key-design-decisions))

```mermaid
sequenceDiagram
    participant U as React Frontend
    participant A as FastAPI
    participant P as Predictor
    participant M as ModelStore
    participant X as XGBoost (MLflow)

    U->>A: POST /predict (raw JSON)
    A->>A: Pydantic validation
    A->>P: predict(application)
    P->>P: apply_string_numeric_parsing<br/>(term, emp_length: str → float)
    P->>M: align to preprocessor.feature_names_in_
    M->>M: ColumnTransformer.transform()<br/>(131 features)
    M->>M: select_pruned_features()<br/>(131 → 116, SHAP-pruned)
    M->>X: predict_proba(116 features)
    X-->>M: probability
    M-->>P: probability
    P-->>A: PredictionResponse
    A-->>U: {default_probability, risk_tier, prediction}
```

### Deployment topology

```mermaid
flowchart TB
    subgraph Vercel["Vercel (CDN)"]
        FE[React Static Build]
    end

    subgraph Render["Render (Docker container)"]
        API[FastAPI + Uvicorn]
        MF[(MLflow SQLite<br/>+ Model Registry)]
        PP[Preprocessor +<br/>Pruned Feature List]
        API --> MF
        API --> PP
    end

    User((User / Interviewer)) -->|HTTPS| FE
    FE -->|CORS-enabled HTTPS| API

    style Vercel fill:#F7F5F0,stroke:#2B3A55
    style Render fill:#F7F5F0,stroke:#2B3A55
```

**Why separate deployment (not one combined service):** independent scaling and release cycles; static frontend belongs on a CDN (fast, cached, free), the API needs a persistent process to hold the loaded model singleton in memory. See [Key Design Decisions](#key-design-decisions) for the full tradeoff discussion.

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Experiment tracking | MLflow (SQLite backend) | Registry-based model versioning over manual `joblib.dump()` |
| Modeling | scikit-learn, XGBoost | XGBoost selected as best performer (PR-AUC), tuned further |
| Hyperparameter tuning | Optuna (TPE sampler) | Bayesian search over grid search; `TimeSeriesSplit` for temporal validity |
| Explainability | SHAP (TreeExplainer) | Global + local explainability; conservative zero-importance pruning |
| Serving | FastAPI | Async-native, Pydantic validation at the boundary, auto-generated OpenAPI docs |
| Rate limiting | slowapi | Per-endpoint, config-driven limits |
| Frontend | React + Vite | React Hook Form + Zod (validation), Framer Motion (signature risk-gauge animation), Tailwind v4 |
| Containerization | Docker (multi-stage build) | Reproducible environment, model artifacts baked into image |
| Deployment | Vercel (frontend) / Render (backend) | CDN for static assets, persistent process for stateful model serving |

---

## Project Structure

```
loan-risk-platform/
├── api/                        # FastAPI serving layer
│   ├── main.py                 # App, routes, CORS, rate limiting, lifespan
│   ├── schema.py                # Pydantic request/response contracts
│   ├── model_loader.py          # MLflow Registry + preprocessor singleton
│   ├── predictor.py              # Raw input → preprocess → predict pipeline
│   └── config.py                 # Typed settings loaded from YAML
├── src/
│   ├── data_ingestion/           # Raw data loading
│   ├── data_validation/          # Schema + target construction
│   ├── feature_engineering/      # Preprocessing, feature selection, splitting
│   ├── training/                 # Baseline + tuned model training
│   ├── tuning/                    # Optuna hyperparameter search
│   ├── evaluation/                # Model-agnostic evaluation logic
│   ├── explainability/            # SHAP computation + pruning
│   └── monitoring/                # (planned — see Next Steps)
├── configs/                       # YAML configuration (no hardcoded values)
├── models/                         # Fitted preprocessor artifact
├── reports/shap/                    # SHAP-pruned feature list
├── tests/                            # API test suite
├── frontend/                          # React client (separate deployable unit)
├── Dockerfile                          # Multi-stage build for the API
└── mlflow.db                            # MLflow tracking backend (SQLite)
```

**Why this structure:** each pipeline stage (ingestion → validation → features → training → eval → inference → monitoring) is a separate module, matching real ML team conventions — no notebooks, no monolithic scripts, no logic embedded across files where it doesn't belong (e.g., evaluation logic lives in `evaluate.py`, not duplicated inside training scripts).

---

## ML Lifecycle

1. **Ingestion & Validation** — load only manifest-approved columns, filter to terminal loan statuses (Fully Paid / Charged Off), construct binary target.
2. **Feature Engineering** — reduce ~151 raw columns to ~61 relevant ones, time-based train/test split at `2017-01-01` (not random — prevents temporal leakage), fit-on-train-only `ColumnTransformer` (median/mode imputation, standard scaling, ordinal encoding for `sub_grade`, one-hot for nominal categoricals).
3. **Baseline Training** — four models (Logistic Regression, Random Forest, XGBoost, MLP), class-weighted (not SMOTE) for the ~20% default rate, tracked in MLflow. XGBoost leads: **PR-AUC 0.4016**, recall 0.668.
4. **SHAP Pruning** — TreeExplainer on XGBoost, 50k stratified sample, conservative exact-zero-importance pruning: **131 → 116 features**, retained set used for all downstream models (deliberately conservative to avoid overfitting the feature set to XGBoost's own biases).
5. **Hyperparameter Tuning** — Optuna TPE, 30 trials, `TimeSeriesSplit(n_splits=3)`, XGBoost only (deliberate resource allocation — documented rationale below). Result: **PR-AUC 0.4061**, registered in MLflow Registry as `loan_default_xgboost_tuned` v1.
6. **Inference API** — FastAPI wrapping the registered model, replicating the exact preprocessing + pruning pipeline from training (two real train/serve-skew bugs found and fixed here — see below).
7. **Frontend + Deployment** — React client, rate limiting, Dockerized deployment.
8. **Monitoring** *(planned)* — Evidently AI data/model drift detection; deliberately sequenced after deployment.

---

## Key Design Decisions

*(Full interview-ready reasoning for each — this is the section to walk an interviewer through.)*

### Why time-based split, not random?
Random splitting on temporal data leaks future information into training (a loan issued in 2018 could end up in the training set while informing predictions "before" it existed in a random split). `2017-01-01` cutoff enforces chronological validity, matching real production deployment (you only ever predict on data that arrives after your training window).

### Why class weighting over SMOTE?
SMOTE generates synthetic minority-class samples that may not reflect real borrower distributions. Class weighting adjusts the loss function directly without altering the underlying data distribution — a more conservative, defensible choice for a regulated domain like credit risk.

### Why PR-AUC over ROC-AUC as the primary metric?
With ~20% positive class rate, ROC-AUC is inflated by the large true-negative count. PR-AUC focuses specifically on positive-class (default) performance, which is the actually costly error to minimize.

### Why MLflow Registry over `joblib.dump()`?
Loading by name + version decouples the serving API from the filesystem — promoting a new model version doesn't require any API code changes, just a registry update and restart. This is the production pattern; manual file paths don't scale past a single developer's laptop.

### Why SHAP pruning *before* Optuna tuning, and why conservative pruning?
Pruning first reduces the tuning search space for all four candidate models fairly (same feature set), rather than tuning first and pruning only for the winner. Conservative (exact-zero-importance only) pruning avoids overfitting the retained feature set to XGBoost's specific biases, since the same pruned set would ideally serve any of the four models.

### Why XGBoost-only for Optuna tuning?
Deliberate resource allocation: XGBoost was the clear baseline leader, and MLP has a structural handicap (no native `class_weight` support) making it a poor tuning candidate. This is a documented tradeoff, not an oversight — LR/RF remain untuned baselines by choice.

### The two real train/serve-skew bugs (strongest interview material in this project)
1. **String-encoded numeric fields** (`term: "36 months"`, `emp_length: "10+ years"`) were parsed to floats *before* the `ColumnTransformer` was fit during training — but the API's inference path initially skipped this parsing step entirely, sending raw strings straight into a fitted `StandardScaler`, causing a hard crash (`could not convert string to float`). **Fix:** import and apply the exact same `apply_string_numeric_parsing` function used at training time, rather than reimplementing parsing logic in the API (single source of truth).
2. **SHAP-pruned feature selection was silently missing from the inference path.** The registered model was trained on 116 SHAP-pruned features, but the API's `ColumnTransformer.transform()` output the full 131-feature set — causing an XGBoost `feature_names mismatch` error. **Fix:** load `pruned_feature_set.yaml` (the same artifact produced during training) and select down to exactly those columns before inference, rather than hardcoding a column list that could drift out of sync.

**The underlying lesson (say this in an interview):** a multi-stage preprocessing pipeline (transform → prune) has multiple *sequential* contracts, not just one schema contract — replicating "the columns match" isn't sufficient if the *values* or the *column subset* were also implicitly transformed at a later training stage that the serving path forgot to mirror.

### Why FastAPI over Flask?
Pydantic validation at the request boundary catches type errors before they reach the model (wrong types at inference time otherwise produce silent garbage predictions, not errors). Auto-generated OpenAPI/Swagger docs. Async-native for future scalability.

### Why application-level rate limiting (slowapi) over infrastructure-level (nginx)?
More visible in the codebase itself (demonstrable engineering decision, not invisible infra config) and appropriate for this project's single-instance scale. **Known limitation, stated explicitly:** `slowapi`'s default in-memory storage is per-process — horizontal scaling across multiple replicas would require a shared backend (Redis) to enforce limits correctly, since each replica would otherwise track its own independent counter.

### Why React over Streamlit for the frontend?
Streamlit is a fast prototyping tool, not a production frontend pattern — using it would undersell the rest of this project's engineering rigor if an interviewer asks "walk me through your frontend architecture." React (even for a single form) is a stronger, more defensible skill investment, deliberately chosen knowing it costs more build time than the simplest possible option.

### Why deploy frontend and backend separately (Vercel + Render), not combined?
Matches actual production architecture: static assets belong on a CDN (fast, cached, free), the API needs a persistent process to hold the loaded model singleton in memory (loading from MLflow Registry takes real time — this must happen once at startup via FastAPI's `lifespan`, not per-request).

### Why Docker for this deployment?
Solves a concrete problem, not just a resume line: hosting platforms often have ephemeral filesystems, so model artifacts (`preprocessor.joblib`, `pruned_feature_set.yaml`) need to be baked into a reproducible image rather than relying on persistent disk or manual upload. Multi-stage build keeps the final runtime image free of build-only tooling.

---

## API Usage

### `POST /predict`

```bash
curl -X POST https://<your-render-url>/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000.0,
    "term": "36 months",
    "sub_grade": "C3",
    "home_ownership": "RENT",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
    "initial_list_status": "w",
    "application_type": "Individual",
    "disbursement_method": "Cash"
  }'
```

**Response:**
```json
{
  "default_probability": 0.342,
  "risk_tier": "medium",
  "prediction": 0,
  "model_name": "loan_default_xgboost_tuned",
  "model_version": "1"
}
```

### `GET /health` — liveness probe (unrated by rate limiting)
### `GET /model-info` — currently loaded model metadata
### `GET /docs` — full interactive OpenAPI documentation

---

## Running Locally

**Backend:**
```bash
uv sync
uv run uvicorn api.main:app --reload
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

**Full pipeline (from raw data):**
```bash
uv run python src/data_validation/validate.py
uv run python src/feature_engineering/preprocess.py
uv run python src/training/train.py
uv run python src/explainability/prune_features.py
uv run python src/tuning/optuna_xgboost.py
```

⚠️ **All commands must run from the project root** — MLflow's `sqlite:///mlflow.db` URI is resolved relative to the process's working directory; running from the wrong directory silently creates a stray, empty database rather than raising an error.

---

## Testing

```bash
uv run python tests/test_api.py            # full suite
uv run python tests/test_api.py --group predict     # targeted group
```

Groups: `health`, `predict`, `validation`, `edge`, `rate_limit`.

---

## Deployment

**Backend (Render, Docker):**
```bash
docker build -t loan-risk-api .
docker run -p 8000:8000 loan-risk-api   # local verification before pushing
```
Connect the repo on Render, select "Docker" as the environment — Render auto-detects the `Dockerfile`.

**Frontend (Vercel):**
Import `frontend/` as the project root, set `VITE_API_BASE_URL` to the live Render URL in Vercel's environment variables.

---

## Known Limitations & Next Steps

Documented explicitly, not hidden — being upfront about these is itself a signal of engineering maturity:

- **Monitoring (Evidently AI) not yet implemented** — deliberately sequenced after deployment; requires a synthetic/production-like data stream to compare against the training-time reference distribution, design TBD.
- **`slowapi` rate limiting is per-process** — would need a Redis-backed store for correct behavior under horizontal scaling.
- **MLflow SQLite backend is baked into the Docker image at build time** — retraining/re-registering a model requires an image rebuild + redeploy; a real production setup would use a remote tracking server with a proper database backend (e.g., Postgres), not a frozen local SQLite file.
- **Only XGBoost was hyperparameter-tuned** — LR/RF remain untuned baselines by deliberate resource-allocation choice.
- **No authentication on the API** — rate limiting is IP-based, which is spoofable/shareable (NAT, corporate networks); a production system would add API keys or user-based limiting.
- **Future considerations (design-only, not built):** feature store, CI/CD pipeline, Kubernetes orchestration, RBAC.

---

## Author's Note

This project was built to demonstrate the full ML engineering lifecycle — not just model training, but the "ops" half that's often missing from portfolio projects: experiment tracking, explainability-driven feature selection, train/serve consistency (and the real bugs that come with it), rate limiting, containerization, and independent multi-service deployment. Every decision above has a documented tradeoff discussion behind it.
