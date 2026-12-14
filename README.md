# 🚲 Real-Time Dynamic Pricing & Demand Forecasting System

An end-to-end machine learning decision engine for urban micromobility (**Capital Bikeshare, Washington, D.C.**). The system forecasts station-level hourly trip demand, computes revenue-maximizing dynamic price multipliers under context-aware elasticity, and serves real-time predictions with **SHAP explainability** through a **FastAPI** microservice and **Streamlit** simulator.

---

## 🎯 Business Problem & Modeling Architecture

Urban bikeshare networks suffer from severe spatial-temporal demand imbalances: commuter hubs overflow during weekday rush hours while quiet residential docks sit underutilized. Because historical public trip logs have static pricing, this system decouples pricing into a **two-stage architecture**:

1. **Stage 1 — Baseline Demand Forecaster ($\hat{D}_0$):**  
   A **LightGBM Regressor** trained with a **Tweedie loss objective** (`tweedie_variance_power=1.3`) to model zero-inflated, right-skewed hourly station counts (`33.4%` zero-demand hours) while guaranteeing strictly non-negative predictions.
2. **Stage 2 — Economic Optimization Layer ($R(p) = p \cdot D(p)$):**  
   Wraps $\hat{D}_0$ inside a constant-elasticity demand curve $D(p) = \hat{D}_0 \cdot (p / p_0)^{-\epsilon}$, where price elasticity $\epsilon$ adapts dynamically to commuter urgency (`is_rush_hour`) and weather friction (`is_raining`), paired with a utilization guardrail that applies a `0.90x` discount during low-demand hours (`< 3 trips/hr`).

---

## 📊 Out-of-Time Validation Results

Evaluated strictly on a chronological holdout window (final 12 days of February 2024 across the top 25 D.C. stations, `7,200` test observations) against a naive same-hour-last-week seasonal baseline (`lag_168h`):

| Model | Test MAE (trips/hr) | Test RMSE (trips/hr) | Test WAPE (%) | Error Reduction vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Seasonal Baseline (`lag_168h`)** | 1.8418 | 2.8385 | 62.69% | — |
| **LightGBM (Tweedie Objective)** | **1.4211** | **2.1379** | **48.37%** | **+22.84% lower MAE** |

*(WAPE is reported alongside MAE/RMSE because standard MAPE is undefined when hourly station demand equals zero).*

---

## 🏗️ System Architecture & Repository Structure

```text
dynamic-pricing-system/
├── api/
│   ├── app.py               # FastAPI service (/predict, /stations, /metrics, /health)
│   └── schemas.py           # Pydantic request/response validation contracts
├── frontend/
│   └── app.py               # Interactive Streamlit & Plotly pricing simulator
├── models/
│   ├── pipeline_v1.joblib   # Serialized LightGBM model, SHAP explainer & station metadata
│   └── metrics_v1.json      # Out-of-time validation report
├── src/
│   ├── ingest.py            # DuckDB ETL + Open-Meteo historical weather API + Parquet export
│   ├── features.py          # Leakage-safe station lags, rolling windows & cyclical sin/cos encodings
│   ├── train.py             # Temporal split, LightGBM training, pricing optimizer & SHAP setup
│   └── inference.py         # Stateful inference service & cyclical SHAP driver aggregation
├── tests/
│   ├── test_features.py     # Unit tests verifying zero future leakage & station isolation
│   └── test_api.py          # Automated FastAPI endpoint & schema validation tests
├── Dockerfile               # Multi-service Python 3.12 + libgomp1 container image
├── docker-compose.yml       # Orchestrates FastAPI (:8000) and Streamlit (:8501) with healthchecks
└── requirements.txt
```

---

## 🚀 Quickstart

### Option 1: Run via Docker Compose (Recommended)
```bash
git clone https://github.com/<your-username>/dynamic-pricing-system.git
cd dynamic-pricing-system
docker compose up --build
```
* **Streamlit Simulator UI:** `http://localhost:8501`
* **FastAPI Interactive Docs (Swagger):** `http://localhost:8000/docs`

### Option 2: Run Locally with Python
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Re-run training pipeline from processed features
python3 -m src.train

# Terminal 1: Start FastAPI inference server
uvicorn api.app:app --reload --port 8000

# Terminal 2: Start Streamlit dashboard
streamlit run frontend/app.py
```

### Run Automated Tests
```bash
pytest -v
```

---

## 🛠️ Tech Stack
* **Data Engineering:** DuckDB, Pandas, NumPy, PyArrow (Parquet), Open-Meteo REST API
* **Machine Learning & Explainability:** LightGBM (Tweedie), SHAP (`TreeExplainer`), Scikit-Learn
* **Serving & UI:** FastAPI, Pydantic v2, Uvicorn, Streamlit, Plotly
* **Quality & DevOps:** Pytest, Docker, Docker Compose
