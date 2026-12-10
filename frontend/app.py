import os
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Reads from Docker environment if containerized, falls back to localhost
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Capital Bikeshare Dynamic Pricing Simulator",
    page_icon="🚲",
    layout="wide",
)

DAYS_OF_WEEK = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

@st.cache_data(ttl=300)
def fetch_stations() -> List[Dict[str, Any]]:
    resp = requests.get(f"{API_URL}/stations", timeout=10)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300)
def fetch_metrics() -> Dict[str, Any]:
    resp = requests.get(f"{API_URL}/metrics", timeout=10)
    resp.raise_for_status()
    return resp.json()


def build_pricing_curve_chart(
    base_demand: float, elasticity: float, best_mult: float, base_price: float = 1.00
) -> go.Figure:
    """ Plots expected demand vs. projected revenue across candidate price multipliers. """
    multipliers = np.linspace(0.85,1.95, 91)
    prices = base_price * multipliers


    demands = base_demand * (multipliers ** (-elasticity))
    revenues = prices * demands

    fig = go.Figure()

    #Revenue Curve (Primary Y-Axis)
    fig.add_trace(
        go.Scatter(
            x=multipliers,
            y=revenues,
            name="Expected Revenue ($)",
            mode="lines",
            line=dict(color="#10B981", width=3),
            yaxis="y1",
        )
    )

    #Demand Curve (Secundary Y-Axis)
    fig.add_trace(
        go.Scatter(
            x=multipliers,
            y=demands,
            name="Expected Demands (Trips/hr)",
            mode="lines",
            line=dict(color="#3B82F6", width=2, dash="dash"),
            yaxis="y2",
        )
    )

    # Highlight Recommended Multiplier
    fig.add_vline(
        x=best_mult,
        line_width=2,
        line_dash="dot",
        line_color="#F59E0B",
        annotation_text=f"Optimal: {best_mult:.2f}x",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Price Elasticity Trade Off: Revenue vs Trip Volume",
        xaxis_title="Price Multiplier (x Base Fare)",
        yaxis=dict(title="Expected Revenue ($)", side="left", showgrid=False),
        yaxis2=dict(
            title="Expected Demand (Trips/hr)",
            side="right",
            overlaying="y",
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_shap_chart(drivers: List[Dict[str, Any]]) -> go.Figure:
    """ Renders horizontal bar chart of grouped SHAP feature contributions. """
    df_shap = pd.DataFrame(drivers).iloc[::-1] # Reverse so largest impact sits on top
    colors = ["#10B981" if val >= 0 else "#EF4444" for val in df_shap["shap_impact"]]

    fig = go.Figure(
        go.Bar(
            x=df_shap["shap_impact"],
            y=df_shap["driver"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:+.3f}" for val in df_shap["shap_impact"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="SHAP Feature Drivers (Log Margin Impact on Demand)",
        xaxis_title="SHAP Contribution",
        yaxis_title="",
        height=380,
        margin=dict(l=20,r=40,t=50,b=20),
    )
    return fig


# ------------------------------------------
# Main UI Layout
# ------------------------------------------
st.title("🚲 Real-Time Dynamic Pricing & Demand Forecaster")
st.markdown(
    "Interactive decision engine powered by **LightGBM (Tweedie)** , **SHAP Explanability**, and **FastAPI**."
)

# Verify backend connectivity
try: 
    stations = fetch_stations()
    metrics = fetch_metrics()
except Exception as exc:
    st.error(f"Could not connect to FastAPI backend at `{API_URL}`. Ensure Uvicorn is running. Error: {exc}")
    st.stop()

# Model validation banner
with st.expander("📊 Out-of-Time Model Validation Benchmark (LightGBM vs Naive Seasonal Baseline)"):
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric(
        "LightGBM Test MAE",
        f"{metrics['lightgbm']['mae']} trips/hr",
        delta=f"-{metrics['mae_improvement_pct']}% error vs baseline",
        delta_color="normal",
    )
    m_col2.metric(
        "Baseline Test MAE (lag_168h)",
        f"{metrics['baseline']['mae']} trips/hr",
    )
    m_col3.metric(
        "LightGBM Test WAPE",
        f"{metrics['lightgbm']['wape_pct']}%",
        delta=f"-{round(metrics['lightgbm']['wape_pct'] - metrics['baseline']['wape_pct'], 2)}% vs baseline",
        delta_color="normal",
    )

# Sidebar Controls
st.sidebar.header("🎛️ Scenario Controls")

station_options = {f"{s['station_name']} ({s['station_id']})": s['station_id'] for s in stations }
selected_label = st.sidebar.selectbox("Select Station", list(station_options.keys()))
selected_station_id = station_options[selected_label]

st.sidebar.subheader("🕒 Time & Calendar")
day_name = st.sidebar.selectbox("Day of Week", list(DAYS_OF_WEEK.keys()), index=1)
hour = st.sidebar.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=8)

st.sidebar.subheader("🌦️ Live Weather Conditions")
temp_c = st.sidebar.slider("Temperature (°C)", min_value=-15.0, max_value=40.0, value=14.0, step=0.5)
precip_mm = st.sidebar.slider("Precipitation (mm/hr)", min_value=0.0, max_value=25.0, value=0.0, step=0.5)
wind_kmh = st.sidebar.slider("Wind Speed (km/h)", min_value=0.0, max_value=60.0, value=12.0, step=1.0)
humidity_pct = st.sidebar.slider("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=5.0)

st.sidebar.subheader("📈 Recent Station Momentum Lags")
lag_1h = st.sidebar.number_input("Trips 1 Hour Ago (lag_1h)", min_value=0.0, max_value=150.0, value=14.0, step=1.0)
lag_2h = st.sidebar.number_input("Trips 2 Hours Ago (lag_2h)", min_value=0.0, max_value=150.0, value=10.0, step=1.0)
lag_3h = st.sidebar.number_input("Trips 3 Hours Ago (lag_3h)", min_value=0.0, max_value=150.0, value=7.0, step=1.0)
lag_24h = st.sidebar.number_input("Trips Same Hour Yesterday (lag_24h)", min_value=0.0, max_value=150.0, value=12.0, step=1.0)
lag_168h = st.sidebar.number_input("Trips Same Hour Last Week (lag_168h)", min_value=0.0, max_value=150.0, value=13.0, step=1.0)

# Call FastAPI /predict endpoint
payload = {
    "station_id": selected_station_id,
    "hour": hour,
    "day_of_week": DAYS_OF_WEEK[day_name],
    "temp_c": temp_c,
    "precip_mm": precip_mm,
    "wind_kmh": wind_kmh,
    "humidity_pct": humidity_pct,
    "lag_1h": lag_1h,
    "lag_2h": lag_2h,
    "lag_3h": lag_3h,
    "lag_24h": lag_24h,
    "lag_168h": lag_168h,
    "base_price": 1.00,
}

response = requests.post(f"{API_URL}/predict",json=payload, timeout=10)
if response.status_code != 200:
    st.error(f"Prediction API error ({response.status_code}): {response.text}")
    st.stop()

result = response.json()
pricing = result["pricing"]

# Top KPI Cards
st.subheader(f"📍 Station: {result['station_name']}")
k1,k2,k3,k4 = st.columns(4)

k1.metric("Predicted Base Demand", f"{result['predicted_base_demand']} trips/hr")
k2.metric(
    "Recommended Price Multiplier",
    f"{pricing['recommended_multiplier']:.2f}x",
    delta=f"Elasticity ε = {pricing['applied_elasticity']}",
    delta_color="off",
)
k3.metric(
    "Expected Post-Price Demand",
    f"{pricing['expected_demand']} trips/hr",
    delta=f"{round(pricing['expected_demand'] - result['predicted_base_demand'], 2)} trips",
)
rev_lift = pricing["optimized_revenue"] - pricing["baseline_revenue"]
k4.metric(
    "Projected Hourly Revenue Index",
    f"${pricing['optimized_revenue']:.2f}",
    delta=f"{rev_lift:+.2f} vs static 1.00x",
)

st.divider()

# Chart Row
c1,c2 = st.columns(2)
with c1:
    st.plotly_chart(
        build_pricing_curve_chart(
            base_demand=result["predicted_base_demand"],
            elasticity=pricing["applied_elasticity"],
            best_mult=pricing["recommended_multiplier"],
        ),
        width="stretch",
    )

with c2:
    st.plotly_chart(
        build_shap_chart(result["feature_drivers"]),
        width="stretch",
    )
