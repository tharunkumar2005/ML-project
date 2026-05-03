from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ANOMALY_MODEL_PATH, FORECAST_MODEL_PATH, SAMPLE_DATA_PATH
from src.data_generator import save_sample_data
from src.features import build_recursive_forecast_frame, create_future_frame, load_energy_data
from src.modeling import load_models
from src.optimizer import APPLIANCE_PROFILES, optimize_appliance_schedule, optimize_default_appliances
from src.recommendations import (
    compute_energy_waste_score,
    estimate_forecast_cost_and_carbon,
    explain_anomalies,
    generate_recommendations,
    simulate_savings,
)
from src.train import train_pipeline
from src.utils import detect_anomalies, model_feature_importance


st.set_page_config(page_title="Smart Energy Analytics", page_icon="⚡", layout="wide")


@st.cache_data
def ensure_data() -> pd.DataFrame:
    if not SAMPLE_DATA_PATH.exists():
        save_sample_data(SAMPLE_DATA_PATH)
    return load_energy_data(SAMPLE_DATA_PATH)


@st.cache_resource
def ensure_models():
    if not FORECAST_MODEL_PATH.exists() or not ANOMALY_MODEL_PATH.exists():
        train_pipeline()
    return load_models()


df = ensure_data()
forecast_model, anomaly_model, metrics = ensure_models()
feature_cols = metrics.get("feature_columns", [])

st.title("Smart Energy Analytics")
st.caption("Forecast usage, detect waste, optimize appliances, and estimate cost and carbon impact.")

with st.sidebar:
    st.header("Controls")
    horizon = st.slider("Forecast horizon", 24, 168, 48, step=24)
    uploaded = st.file_uploader("Upload electricity CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        st.success("Uploaded dataset loaded for this session.")
    if st.button("Retrain models"):
        train_pipeline()
        st.cache_resource.clear()
        st.rerun()

future = create_future_frame(df, horizon)
forecast = build_recursive_forecast_frame(df, future, forecast_model, feature_cols)
anomalies = detect_anomalies(df, anomaly_model, feature_cols)
waste_score = compute_energy_waste_score(df.tail(24 * 30), len(anomalies.tail(24 * 30)))
forecast_cost, forecast_carbon = estimate_forecast_cost_and_carbon(forecast)

latest_24 = df.tail(24)["consumption_kwh"].sum()
forecast_total = forecast["predicted_kwh"].sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest 24h Usage", f"{latest_24:.2f} kWh")
col2.metric("Forecast Usage", f"{forecast_total:.2f} kWh")
col3.metric("Forecast Cost", f"INR {forecast_cost:.2f}")
col4.metric("Waste Score", f"{waste_score}/100")

tabs = st.tabs(["Dashboard", "Forecast", "Anomalies", "Optimizer", "What-If", "Explainability"])

with tabs[0]:
    st.subheader("Consumption Overview")
    recent = df.tail(24 * 14)
    fig = px.line(recent, x="timestamp", y="consumption_kwh", title="Recent Electricity Consumption")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Personalized Recommendations")
    for rec in generate_recommendations(df.tail(24 * 30), waste_score, forecast_total):
        st.info(rec)

    st.subheader("Impact Summary")
    c1, c2 = st.columns(2)
    c1.metric("Predicted carbon impact", f"{forecast_carbon:.2f} kg CO2")
    c2.metric("Detected anomalies", len(anomalies))

with tabs[1]:
    st.subheader("Future Usage Forecast")
    fig = px.line(forecast, x="timestamp", y="predicted_kwh", title="Predicted Electricity Consumption")
    st.plotly_chart(fig, width="stretch")
    forecast_table = forecast[["timestamp", "predicted_kwh", "temperature_c"]].copy()
    forecast_table[["predicted_kwh", "temperature_c"]] = forecast_table[["predicted_kwh", "temperature_c"]].round(3)
    st.dataframe(forecast_table, width="stretch")

with tabs[2]:
    st.subheader("Unusual Consumption Events")
    if anomalies.empty:
        st.success("No anomalies detected.")
    else:
        st.dataframe(
            anomalies[["timestamp", "consumption_kwh", "temperature_c", "anomaly_score"]].tail(30),
            width="stretch",
        )
        for message in explain_anomalies(anomalies):
            st.warning(message)

with tabs[3]:
    st.subheader("Appliance Usage Optimizer")
    st.write("Default flexible-appliance suggestions")
    st.dataframe(pd.DataFrame(optimize_default_appliances(forecast)), width="stretch")

    appliance = st.selectbox("Choose appliance", list(APPLIANCE_PROFILES.keys()))
    profile = APPLIANCE_PROFILES[appliance]
    duration = st.number_input("Duration in hours", min_value=1, max_value=8, value=int(profile["duration"]))
    power = st.number_input("Power in kW", min_value=0.1, max_value=5.0, value=float(profile["power_kw"]), step=0.05)
    custom = optimize_appliance_schedule(forecast, appliance, int(duration), float(power))
    st.json({key: str(value) for key, value in custom.items()})

with tabs[4]:
    st.subheader("What-If Savings Simulator")
    reduction = st.slider("Reduce daily energy usage by", 1, 40, 10, format="%d%%")
    daily_kwh = st.number_input("Current average daily usage", min_value=1.0, value=float(df.tail(24 * 30)["consumption_kwh"].sum() / 30))
    tariff = st.number_input("Average tariff per kWh", min_value=1.0, value=7.0)
    savings = simulate_savings(daily_kwh, reduction, tariff)
    s1, s2, s3 = st.columns(3)
    s1.metric("Monthly kWh saved", savings["saved_kwh_per_month"])
    s2.metric("Monthly cost saved", f"INR {savings['saved_cost_per_month']}")
    s3.metric("Monthly CO2 saved", f"{savings['saved_carbon_kg_per_month']} kg")

with tabs[5]:
    st.subheader("Model Performance")
    st.json({key: value for key, value in metrics.items() if key != "feature_columns"})
    st.subheader("Feature Importance")
    importance = model_feature_importance(forecast_model, feature_cols)
    if importance.empty:
        st.info("Feature importance is not available for this model.")
    else:
        fig = px.bar(importance.head(10), x="importance", y="feature", orientation="h", title="Top Forecast Drivers")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(importance, width="stretch")

