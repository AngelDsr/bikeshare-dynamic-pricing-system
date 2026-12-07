from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from src.train import optimize_price_multiplier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pipeline_v1.joblib"

class PricingInferenceService:
    """ Encapsulates model loading, feature assembly, pricing optimization and SHAP explainability """

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}. Run src/train.py first.")
    
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.explainer = artifact["explainer"]
        self.feature_cols: List[str] = artifact["feature_cols"]
        self.station_categories: List[str] = artifact["station_categories"]
        self.station_lookup: Dict[str, Dict[str,Any]] = artifact["station_lookup"]
        self.metrics: Dict[str, Any] = artifact["metrics"]

    def _build_feature_row(self, payload: Dict[str, Any]) -> pd.DataFrame:
        """ Converts raw scenario inputs into the exact 20-column DataFrame expected by LightGBM."""
        hour = int(payload["hour"])
        dow = int(payload["day_of_week"])
        is_weekend = int(dow >= 5)
        is_rush_hour = int((is_weekend == 0) and (hour in [7, 8, 9, 16, 17, 18 ,19]))
        is_raining = int(payload["precip_mm"] > 0.01)

        lag_1h = float(payload["lag_1h"])
        lag_2h = float(payload["lag_2h"])
        lag_3h = float(payload["lag_3h"])
        lag_24h = float(payload["lag_24h"])
        lag_168h = float(payload["lag_168h"])

        rolling_mean_3h = float(np.mean([lag_1h, lag_2h, lag_3h]))
        rolling_mean_24h = float(payload.get("rolling_mean_24h", (lag_1h + lag_24h) / 2.0))
        demand_velocity_1h = lag_1h - lag_2h

        row = {
            "station_id_cat": pd.Categorical(
                [str(payload["station_id"])], categories=self.station_categories
            ),
            "hour_sin": np.sin(2 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "temp_c": float(payload["temp_c"]),
            "precip_mm": float(payload["precip_mm"]),
            "wind_kmh": float(payload["wind_kmh"]),
            "humidity_pct": float(payload["humidity_pct"]),
            "is_raining": is_raining,
            "lag_1h": lag_1h,
            "lag_2h": lag_2h,
            "lag_3h": lag_3h,
            "lag_24h": lag_24h,
            "lag_168h": lag_168h,
            "rolling_mean_3h": rolling_mean_3h,
            "rolling_mean_24h": rolling_mean_24h,
            "demand_velocity_1h": demand_velocity_1h,
        }
        return pd.DataFrame(row)[self.feature_cols]

    def _explain_prediction(self, X_row: pd.DataFrame) -> List[Dict[str, Any]]:
        """ Computes SHAP values and aggregates cyclical sin/cos pairs into readable concepts."""
        shap_vals = self.explainer.shap_values(X_row)[0]
        raw_shap = dict(zip(self.feature_cols, shap_vals))

        # Group paired cyclical features into business-friendly drivers
        grouped_drivers = {
            "Recent Demand(1h-3h Lags)": (
                raw_shap["lag_1h"]
                + raw_shap["lag_2h"]
                + raw_shap["lag_3h"]
                + raw_shap["rolling_mean_3h"]
                + raw_shap["demand_velocity_1h"]
            ),
            "Historical Baseline (24h & 7d Lags)": (
                raw_shap["lag_24h"] + raw_shap["lag_168h"] + raw_shap["rolling_mean_24h"]
            ),
            "Time of Day & Rush Hour": (
                raw_shap["hour_sin"] + raw_shap["hour_cos"] + raw_shap["is_rush_hour"]
            ),
            "Day of Week": raw_shap["dow_sin"] + raw_shap["dow_cos"] + raw_shap["is_weekend"],
            "Weather Conditions": (
                raw_shap["temp_c"]
                + raw_shap["precip_mm"]
                + raw_shap["wind_kmh"]
                + raw_shap["humidity_pct"]
                + raw_shap["is_raining"]
            ),
            "Station Location Effect": raw_shap["station_id_cat"],
        }

        sorted_drivers = sorted(
            grouped_drivers.items(), key=lambda item: abs(item[1]), reverse=True
        )
        return [
            {"driver":name, "shap_impact": round(float(val), 4)}
            for name, val in sorted_drivers
        ]

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        station_id = str(payload["station_id"])
        if station_id not in self.station_lookup:
            raise ValueError(f"Unknown station_id '{station_id}'.")

        X_row = self._build_feature_row(payload)
        base_demand = float(np.clip(self.model.predict(X_row)[0], 0.0, None))

        pricing = optimize_price_multiplier(
            base_demand=base_demand,
            is_rush_hour=int(X_row["is_rush_hour"].iloc[0]),
            is_raining=int(X_row["is_raining"].iloc[0]),
            base_price=float(payload.get("base_price", 1.00)),
        )

        drivers = self._explain_prediction(X_row)
        station_info = self.station_lookup[station_id]

        return {
            "station_id": station_id,
            "station_name": station_info["station_name"],
            "predicted_base_demand": round(base_demand, 2),
            "pricing": pricing,
            "feature_drivers": drivers,
        }

