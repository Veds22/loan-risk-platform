# loan-risk-platform

A production-style ML/MLOps system predicting loan default risk on Lending Club data (2007–2018Q2), built end-to-end: data pipeline → experiment tracking → model tuning → explainability → serving API → frontend → containerized deployment.

**🔗 Live Frontend:** [loan-risk-platform-one.vercel.app](https://loan-risk-platform-one.vercel.app)

**🔗 API Docs (Swagger):** [loan-risk-platform-lsks.onrender.com/docs](https://loan-risk-platform-lsks.onrender.com/docs)

> Note: the backend is hosted on Render's free tier, which spins down after inactivity. The first request after idle time may take 30–60 seconds while the container restarts.

---

## Table of Contents

- [Screenshots](#screenshots)
- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [ML Lifecycle](#ml-lifecycle)
- [Key Design Decisions](#key-design-decisions)
- [API Usage](#api-usage)
- [Running Locally](#running-locally)
- [Testing](#testing)
- [Deployment](#deployment)
- [Roadmap](#roadmap)

---

## Screenshots

### Prediction Dashboard
![Prediction dashboard](doc-images/dashboard.png)

### System Architecture
![Architecture flow](doc-images/architecture-flow.png)

### MLflow Model Registry
![Model registry](doc-images/model-registry.png)

### MLflow Experiment Runs
![Model runs](doc-images/model-runs.png)

### SHAP Feature Importance
![SHAP summary plot](doc-images/shap-summary.png)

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

### Inference request flow

```mermaid
sequenceDiagram
    participant U as React Frontend
    participant A as FastAPI
    participant P as Predictor
    participant M as ModelStore
    participant X as XGBoost

    U->>A: POST /predict (raw JSON)
    A->>A: Pydantic validation
    A->>P: predict(application)
    P->>P: parse string-encoded numeric fields<br/>(term, emp_length)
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
        PP[Exported Model +<br/>Preprocessor +<br/>Pruned Feature List]
        API --> PP
    end

    User((User)) -->|HTTPS| FE
    User((User)) -->|HTTPS| FE
    FE -->|CORS-enabled HTTPS| API

    style Vercel fill:#F7F5F0,stroke:#2B3A55
    style Render fill:#F7F5F0,stroke:#2B3A55
```

**Why separate deployment, not one combined service:** independent scaling and release cycles — static frontend belongs on a CDN, the API needs a persistent process to hold the loaded model singleton in memory.

---

## Tech Stack

### Quick reference

| Layer | Technology | Why |
|---|---|---|
| Experiment tracking | MLflow | Registry-based model versioning over manual `joblib.dump()` |
| Modeling | scikit-learn, XGBoost | XGBoost selected as best performer (PR-AUC), tuned further |
| Hyperparameter tuning | Optuna (TPE sampler) | Bayesian search over grid search; `TimeSeriesSplit` for temporal validity |
| Explainability | SHAP (TreeExplainer) | Global + local explainability; conservative zero-importance pruning |
| Serving | FastAPI | Async-native, Pydantic validation at the boundary, auto-generated OpenAPI docs |
| Rate limiting | slowapi | Per-endpoint, config-driven limits |
| Frontend | React + Vite | React Hook Form + Zod (validation), Framer Motion (risk-gauge animation), Tailwind v4 |
| Containerization | Docker (multi-stage build) | Reproducible environment, model artifacts baked into image |
| Deployment | Vercel (frontend) / Render (backend) | CDN for static assets, persistent process for stateful model serving |

### Discussion — rationale and tradeoffs

**MLflow.** Chosen over manually saving models with a naming convention — gives versioned model loading by name, a queryable run history, and decouples the serving layer from filesystem paths. *Tradeoff:* the local file-based backend stores absolute paths at registration time, which broke model loading when deployed from a Windows dev machine to a Linux container. Resolved by exporting the registered model to a portable directory for serving-time loading, keeping MLflow itself for tracking during development.

**scikit-learn + XGBoost.** Four models compared on equal footing (Logistic Regression, Random Forest, XGBoost, MLP) rather than committing to one architecture upfront. XGBoost won on PR-AUC and became the sole tuning target — a deliberate resource-allocation decision.

**Optuna.** Chosen over `GridSearchCV`/`RandomizedSearchCV` — its TPE sampler builds a probabilistic model of promising hyperparameter regions rather than searching a fixed grid, meaningfully more sample-efficient for the same trial budget. Paired with `TimeSeriesSplit` (not `KFold`) since random fold assignment on time-ordered data leaks future information into validation folds.

**SHAP.** Chosen over built-in feature importances for both global and per-prediction attribution, with a solid theoretical foundation (Shapley values). Used here for conservative, exact-zero-importance pruning (131→116 features) before tuning — deliberately conservative to avoid overfitting the retained feature set to XGBoost's own biases.

**FastAPI.** Chosen over Flask — Pydantic validation at the request boundary catches malformed input before it reaches the model; without this, wrong types at inference time produce silent garbage predictions rather than a clear error. Auto-generated OpenAPI docs with zero extra code.

**slowapi.** Chosen over infrastructure-level rate limiting for visibility in the application code itself. *Known tradeoff:* default in-memory storage is per-process — horizontal scaling would require a shared backend (Redis) to enforce limits correctly across replicas.

**React + Vite.** Chosen over Streamlit, deliberately trading build speed for a stronger frontend engineering signal. React Hook Form + Zod mirrors the backend's Pydantic validation as a dual-validation strategy — fast client feedback plus authoritative server-side enforcement.

**Docker.** Solves a concrete deployment problem: hosting platforms often have ephemeral filesystems, so model artifacts are baked into a reproducible image rather than relying on persistent disk. Multi-stage build keeps the runtime image free of build-only tooling.

**Vercel + Render.** Independent deployment rather than one combined service — static assets belong on a CDN, the API needs a persistent process since the model loads once into memory at startup and is reused across requests.

---

## Project Structure

```
loan-risk-platform/
├── api/                        # FastAPI serving layer
│   ├── main.py                 # App, routes, CORS, rate limiting, lifespan
│   ├── schema.py                # Pydantic request/response contracts
│   ├── model_loader.py          # Model + preprocessor singleton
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
│   └── monitoring/                # Planned — see Roadmap
├── configs/                       # YAML configuration
├── models/                         # Fitted preprocessor + exported model
├── reports/shap/                    # SHAP-pruned feature list, plots
├── tests/                            # API test suite
├── frontend/                          # React client (independently deployed)
├── Dockerfile                          # Multi-stage build for the API
└── scripts/                             # Deployment/export utilities
```

---

## ML Lifecycle

1. **Ingestion & Validation** — load manifest-approved columns, filter to terminal loan statuses, construct binary target.
2. **Feature Engineering** — reduce ~151 raw columns to ~61 relevant ones, time-based train/test split at `2017-01-01` (prevents temporal leakage), fit-on-train-only `ColumnTransformer`.
3. **Baseline Training** — four models, class-weighted for the ~20% default rate, tracked in MLflow. XGBoost leads: **PR-AUC 0.4016**, recall 0.668.
4. **SHAP Pruning** — TreeExplainer on XGBoost, conservative zero-importance pruning: **131 → 116 features**.
5. **Hyperparameter Tuning** — Optuna TPE, `TimeSeriesSplit`, XGBoost only. Result: **PR-AUC 0.4061**, registered in MLflow Registry.
6. **Inference API** — FastAPI wrapping the exported model, replicating the exact preprocessing + pruning pipeline from training.
7. **Frontend + Deployment** — React client, rate limiting, Dockerized, deployed to Render + Vercel.

---

## Key Design Decisions

**Why time-based split, not random?** Random splitting on temporal data leaks future information into training. A `2017-01-01` cutoff enforces chronological validity, matching real deployment conditions.

**Why class weighting over SMOTE?** SMOTE generates synthetic minority-class samples that may not reflect real borrower distributions. Class weighting adjusts the loss function directly without altering the underlying data.

**Why PR-AUC over ROC-AUC?** With ~20% positive class rate, ROC-AUC is inflated by the large true-negative count. PR-AUC focuses specifically on positive-class (default) performance.

**Why SHAP pruning before Optuna tuning, and why conservative?** Pruning first reduces the search space fairly across all four candidate models. Conservative (exact-zero-importance only) pruning avoids overfitting the retained set to XGBoost's specific biases.

**The train/serve consistency challenge.** The serving pipeline needed to exactly replicate two training-time steps that weren't part of the model's public schema: (1) parsing string-encoded numeric fields (`"36 months"` → `36.0`) before preprocessing, and (2) selecting down to the SHAP-pruned 116-feature set before inference. Both are solved by importing the exact functions/artifacts used at training time rather than reimplementing logic in the API — a single source of truth for each transformation stage.

**MLflow registry portability.** The local file-based registry stores absolute filesystem paths at registration time, which breaks when a model registered on one machine is loaded inside a different environment (e.g., a Linux Docker container). Resolved by exporting the registered model to a self-contained, portable directory used specifically for serving.

---

## API Usage

**Interactive docs:** [loan-risk-platform-lsks.onrender.com/docs](https://loan-risk-platform-lsks.onrender.com/docs)

### `POST /predict`

```bash
curl -X POST https://loan-risk-platform-lsks.onrender.com/predict \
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

### `GET /health` — liveness probe
### `GET /model-info` — currently loaded model metadata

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

⚠️ Run backend commands from the project root — relative paths in configuration are resolved against the working directory.

---

## Testing

```bash
uv run python tests/test_api.py                    # full suite
uv run python tests/test_api.py --group predict     # targeted group
```

Groups: `health`, `predict`, `validation`, `edge`, `rate_limit`.

---

## Deployment

**Backend (Render, Docker):**
```bash
docker build -t loan-risk-api .
docker run -p 8000:8000 loan-risk-api   # local verification before deploying
```

**Frontend (Vercel):** deployed from `frontend/` as the project root, with `VITE_API_BASE_URL` set to the live Render URL.
