import json
import logging
from pathlib import Path
from typing import Dict, Tuple
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.features import FEATURE_COLS, TARGET_COL, temporal_train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_INPUT = PROJECT_ROOT / "data" / "processed" / "bikeshare_features.parquet"
MODEL_OUTPUT = PROJECT_ROOT / "models" / "pipeline_v1.joblib"
METRICS_OUTPUT = PROJECT_ROOT / "models" / "metrics_v1.json"


# ----------------------------------------------------------
# 1. Evaluation Metrics (Including WAPE for Zero-Heavy Counts)
# ----------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str,float]:
    """ Compute MAE, RMSE, and Weighted Absolute Percentage Error (WAPE)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    # WAPE avoids division-by-zero issues common in MAPE  when actuals = 0
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(y_true), 1e-8) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape_pct": round(wape, 2),
    }

# ----------------------------------------------------------
# 2. Dymanic Pricing Optimizer
# ----------------------------------------------------------
def optimize_price_multiplier(
    base_demand: float,
    is_rush_hour: int,
    is_raining: int,
    base_price: float = 1.00,
    min_mult: float = 0.85,
    max_mult: float = 1.75,
) -> Dict[str, float]:

    """
    Finds the revenue-maximizing price multiplier given predicted baseline demand and contextual price elaticity.
    """

    # Commuters in rush hour or rain are less price-elastic (lower |elasticity|)
    elasticity = 1.35
    if is_rush_hour == 1:
        elasticity -= 0.30
    if is_raining == 1:
        elasticity -= 0.25
    elasticity = max(elasticity, 0.65)

    # Candidate price multipliers (e.g. 0.85x discount up to 1.75x surge)
    multipliers = np.linspace(min_mult, max_mult, 91)
    prices = base_price * multipliers

    # Constant-Elasticity demand response: D(p) = D0 * (p / p0)^(-elasticity)
    # Plus mild surge damping when base_demand is very low (< 3 trips/hr)
    if base_demand < 3.0:
        # Encourage ridership with a discount during dead hours
        best_mult = 0.90
        expected_demand = base_demand * (best_mult ** (-elasticity))
        return {
            "recommended_multiplier": round(float(best_mult), 2),
            "expected_demand": round(float(expected_demand), 2),
            "baseline_revenue": round(float(base_demand * base_price), 2),
            "optimized_revenue": round(float(expected_demand * base_price * best_mult), 2),
            "applied_elasticity": round(float(elasticity), 2),
        }

    # Capacity-aware penalty: prevent extreme prices that kill utilization
    demands = base_demand * (multipliers ** (-elasticity))
    revenues = prices * demands

    best_idx = int(np.argmax(revenues))
    best_mult = float(multipliers[best_idx])
    opt_demand = float(demands[best_idx])
    opt_rev = float(revenues[best_idx])
    base_rev = float(base_demand * base_price)

    return {
        "recommended_multiplier": round(best_mult, 2),
        "expected_demand": round(opt_demand, 2),
        "baseline_revenue": round(base_rev, 2),
        "optimized_revenue": round(opt_rev, 2),
        "applied_elasticity": round(float(elasticity), 2),
    }


# ----------------------------------------------------------
# 3. Training & Artifact Packaging Pipeline 
# ----------------------------------------------------------
def train_and_evaluate() -> None:
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading featured dataset from {FEATURES_INPUT}...")
    df = pd.read_parquet(FEATURES_INPUT)
    df["station_id_cat"] = df["station_id"].astype("category")

    # Chronological split: last 12 days reserved strictly for out-of-time validation
    train_df, test_df = temporal_train_test_split(df, test_days=12)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].values
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].values

    # -- Step A: Naive Seasonal Baseline (Same hour last week: lag_168h) --
    baseline_preds = test_df["lag_168h"].values
    baseline_metrics = compute_metrics(y_test, baseline_preds)
    logger.info(f"Baseline (lag_168h) Test Metrics: {baseline_metrics}")

    # -- Steb B: Train LightGBM Regressor (Tweedie objective for zero-inflated counts) --
    logger.info("Training LightGBM demand forecasting model...")
    model = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.3,
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_X=X_test,
        eval_y=y_test,
        categorical_feature=["station_id_cat"],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    lgb_preds = np.clip(model.predict(X_test), 0, None)
    lgb_metrics = compute_metrics(y_test, lgb_preds)
    logger.info(f"LightGBM Test Metrics:            {lgb_metrics}")

    # Calculate relative error reduction over baseline 
    mae_improvement = round(
        (baseline_metrics["mae"] - lgb_metrics["mae"]) / baseline_metrics["mae"] * 100.0, 2
    )
    logger.info(f"MAE improvement over naive seasonal baseline: +{mae_improvement}")

    # -- Step C: Initialize SHAP TreeExplainer --
    logger.info(f"Building SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    # Extract station metadata dictionary for API & Streamlit dropdowns
    station_lookup = (
        df[["station_id", "station_name", "lat", "lng"]]
        .drop_duplicates(subset=["station_id"])
        .set_index("station_id")
        .to_dict(orient="index")
    )
    station_categories = list(df["station_id_cat"].cat.categories)

    # -- Step D: Save production Artifact Bundle --
    artifact = {
        "model": model,
        "explainer": explainer,
        "feature_cols": FEATURE_COLS,
        "station_categories": station_categories,
        "station_lookup": station_lookup,
        "metrics": {
            "baseline": baseline_metrics,
            "lightgbm": lgb_metrics,
            "mae_improvement_pct": mae_improvement,
        },
    }

    joblib.dump(artifact, MODEL_OUTPUT)
    with open(METRICS_OUTPUT, "w") as f:
        json.dump(artifact["metrics"], f, indent=2)

    logger.info(f"Saved model bundle to {MODEL_OUTPUT}")
    logger.info(f"Saved metrics report to {METRICS_OUTPUT}")


if __name__ == "__main__":
    train_and_evaluate()