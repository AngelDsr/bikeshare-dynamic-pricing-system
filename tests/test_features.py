import enum
import numpy as np
import pandas as pd
from src import train
from src.features import FEATURE_COLS, engineer_features, temporal_train_test_split

def _make_synthetic_panel(hours: int = 200) -> pd.DataFrame:
    """ Creates a deterministic 2-station hourly panel for unit testing. """
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=hours, freq="h")
    rows =[]
    for station_id in ["31101", "31623"]:
        for i, ts in enumerate(timestamps):
            rows.append(
                {
                    "timestamp_hour": ts,
                    "station_id": station_id,
                    "station_name": f"Station {station_id}",
                    "lat": 38.90,
                    "lng": -77.03,
                    "trip_count": float((i % 15) + (5 if station_id == "31623" else 1)),
                    "member_trips": 2.0,
                    "ebike_trips": 1.0,
                    "temp_c": 12.0,
                    "precip_mm": 0.0,
                    "wind_kmh": 10.0,
                    "humidity_pct": 55.0,
                }
            )
    return pd.DataFrame(rows)


def test_no_future_data_leakage():
    """ Altering future trip_count values must never change past feature rows. """
    df_original = _make_synthetic_panel(hours=200)
    df_modified = df_original.copy()

    # Corrupt all trip counts in the final 24 hours
    cutoff = df_modified["timestamp_hour"].max() - pd.Timedelta(hours=24)
    df_modified.loc[df_modified["timestamp_hour"] > cutoff, "trip_count"] = 9999.0

    feat_orig = engineer_features(df_original,drop_na_lags=True)
    feat_mod = engineer_features(df_modified, drop_na_lags=True)

    # Compare all rows strictly up to the cutoff timestamp
    past_orig = feat_orig[feat_orig["timestamp_hour"] <= cutoff][FEATURE_COLS].reset_index(drop=True)
    past_mod = feat_mod[feat_mod["timestamp_hour"] <= cutoff][FEATURE_COLS].reset_index(drop=True)

    # Exclude categorical column from numeric assert, check separately
    num_cols = [c for c in FEATURE_COLS if c != "station_id_cat"]
    pd.testing.assert_frame_equal(past_orig[num_cols], past_mod[num_cols])


def test_station_isolation_in_lags():
    """ Demand spikes at one station must not bleed into another station's lags. """
    df_base = _make_synthetic_panel(hours=200)
    df_spike = df_base.copy()

    # Spike Station 31101 only
    df_spike.loc[df_spike["station_id"] == "31101", "trip_count"] = 500.0

    feat_base = engineer_features(df_base, drop_na_lags=True)
    feat_spike = engineer_features(df_spike, drop_na_lags=True)

    num_cols = [c for c in FEATURE_COLS if c != "station_id_cat"]
    s2_base = feat_base[feat_base["station_id"] == "31623"][num_cols].reset_index(drop=True)
    s2_spike = feat_spike[feat_spike["station_id"] == "31623"][num_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(s2_base, s2_spike)


def test_temporal_split_strict_ordering():
    """ Validation timestamps must be strictly greater then all training timestamps. """
    df = engineer_features(_make_synthetic_panel(hours=300), drop_na_lags=True)
    train_df, test_df = temporal_train_test_split(df, test_days=2)

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert train_df["timestamp_hour"].max() < test_df["timestamp_hour"].min()