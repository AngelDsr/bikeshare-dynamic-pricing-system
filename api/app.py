from contextlib import asynccontextmanager
from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from api.schemas import PredictionRequest, PredictionResponse
from src.inference import PricingInferenceService

service_state: Dict[str,Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifact once at startup
    service_state["inference"] = PricingInferenceService()
    yield
    service_state.clear()


app = FastAPI(
    title="Dynamic Pricing & Demand Forecasting API",
    description="Real-time station demand prediction, price optimization, and SHAP explainability.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": "inference" in service_state}

@app.get("/stations")
def list_stations():
    svc: PricingInferenceService = service_state["inference"]
    return [
        {"station_id": sid, **meta}
        for sid, meta in svc.station_lookup.items()
    ]

@app.get("/metrics")
def get_model_metrics():
    svc: PricingInferenceService = service_state["inference"]
    return svc.metrics

@app.post("/predict", response_model=PredictionResponse)
def predict_pricing(request: PredictionRequest):
    svc: PricingInferenceService = service_state["inference"]
    try:
        return svc.predict(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))