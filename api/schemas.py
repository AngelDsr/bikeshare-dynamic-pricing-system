from typing import List
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    station_id: str = Field(..., description="Capital Bikeshare station ID", examples=["31623"])
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)", examples=[8])
    day_of_week: int = Field(..., ge=0, le=6, description="0=Monday, 6=Sunday", examples=[2])
    temp_c: float = Field (..., ge=-30.0, le=50.0, examples=[14.5])
    precip_mm: float = Field (0.0, ge=0.0, le=200.0, examples=[0.0])
    wind_kmh: float = Field (10.0, ge=0.0, le=150.0, examples=[12.0])
    humidity_pct: float = Field (60.0, ge=0.0, le=100.0, examples=[55.0])
    lag_1h: float = Field (..., ge=0.0, examples=[12.0])
    lag_2h: float = Field (..., ge=0.0, examples=[9.0])
    lag_3h: float = Field (..., ge=0.0, examples=[6.0])
    lag_24h: float = Field (..., ge=0.0, examples=[11.0])
    lag_168h: float = Field (..., ge=0.0, examples=[13.0])
    base_price: float = Field (1.0, gt=0.0, examples=[1.00])

class PricingRecommendation(BaseModel):
    recommended_multiplier: float
    expected_demand: float
    baseline_revenue: float
    optimized_revenue: float
    applied_elasticity: float


class FeatureDriver(BaseModel):
    driver: str
    shap_impact: float

class PredictionResponse(BaseModel):
    station_id: str
    station_name: str
    predicted_base_demand: float
    pricing: PricingRecommendation
    feature_drivers: List[FeatureDriver]

    