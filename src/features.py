import logging 
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_INPUT = PROJECT_ROOT / "data" / "processed" / "bikeshare_hourly.parquet"
FEATURES_OUTPUT = PROJECT_ROOT / "data" / "processed" / "bikeshare_features.parquet"

# Explicit feature list shared between training and inference
FEATURE_COLS: List[str] = [
    "station_id_cat",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_rush_hour",
    "temp_c",
    "precip_mm",
    "wind_kmh",
    "humidity_pct",
    "is_raining",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_3h",
    "rolling_mean_24h",
    "demand_velocity_1h",
]

TARGET_COL = "trip_count"

def engineer_features(df: pd.DataFrame, drop_na_lags: bool = True) -> pd.DataFrame:
    """
    Transforms hourly station panel data into ML-ready features.
    Strictly grouped by station_id and sorted chronologically to prevent leakage.
    """

    data = df.copy()
    data["timestamp_hour"] = pd.to_datetime(data["timestamp_hour"])
    data = data.sort_values(["station_id", "timestamp_hour"]).reset_index(drop=True)

    # 1. Categorical encoding for LightGBM native categorical handling
    data["station_id_cat"] = data["station_id"].astype("category")

    # 2. Calendar & Cyclical Encodings
    hour = data["timestamp_hour"].dt.hour
    dow = data["timestamp_hour"].dt.day_of_week # Monday = 0, Sunday = 6

    data["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    data["is_weekend"] = (dow >=5).astype(int)
    # Weekday commuter peaks: 7-9 AM and 4-7 PM
    data["is_rush_hour"] = (
        (data["is_weekend"] == 0) & (hour.isin([7, 8, 9, 16, 17, 18, 19]))
    ).astype(int)

    # 3. Weather Indicators
    data["is_raining"] = (data["precip_mm"] > 0.01).astype(int)

    # 4. Station-Isolated Lag Features (only using past observations)
    grouped = data.groupby("station_id", observed=True)["trip_count"]

    data["lag_1h"] = grouped.shift(1)
    data["lag_2h"] = grouped.shift(2)
    data["lag_3h"] = grouped.shift(3)
    data["lag_24h"] = grouped.shift(24) # Same hour yesterday
    data["lag_168h"] = grouped.shift(168) # Same hour last week (7 * 24)

    # 5. Rolling Aggregations (shifted by 1 hour so current target is not included)
    data["rolling_mean_3h"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    data["rolling_mean_24h"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=1).mean()
    )

    # Demand momentum: difference between 1h ago and 2h ago
    data["demand_velocity_1h"] = data["lag_1h"] - data["lag_2h"]

    if drop_na_lags:
        before = len(data)
        # Drop the first 7 days (168h) per station where lag_168 is NaN
        data = data.dropna(subset=["lag_168h"]).reset_index(drop=True)
        logger.info(f"Dropped {before - len(data):,} warm-up rows (first 168h per station).")

    return data

def temporal_train_test_split(
    df: pd.DataFrame, test_days: int = 12
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits panel data chronologically so validation strictly tests future generalization.
    """

    max_ts = df["timestamp_hour"].max()
    cutoff_ts = max_ts - pd.Timedelta(days=test_days)

    train_df = df[df["timestamp_hour"] <= cutoff_ts].copy()
    test_df = df[df["timestamp_hour"] > cutoff_ts].copy()

    logger.info(
        f"Temporal split at {cutoff_ts}: "
        f"Train={len(train_df):,} rows | Test={len(test_df):,} rows"
    )
    return train_df, test_df

if __name__ == "__main__":
    logger.info(f"Loading processed dataset from {PROCESSED_INPUT}...")
    raw_panel = pd.read_parquet(PROCESSED_INPUT)
    featured_df = engineer_features(raw_panel, drop_na_lags=True)
    featured_df.to_parquet(FEATURES_OUTPUT, index=False)
    logger.info(f"Saved {len(featured_df):,} featured rows to {FEATURES_OUTPUT}")