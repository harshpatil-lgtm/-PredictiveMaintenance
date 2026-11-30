import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# Load trained model
model = joblib.load("models/failure_model.pkl")

# Dashboard settings
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide"
)

st.title("Predictive Maintenance Dashboard")
st.caption("Machine monitoring and failure prediction using Machine Learning")

# Alert threshold
threshold = st.sidebar.slider(
    "Failure Alert Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.70,
    step=0.05
)

# Generate sensor readings
def generate_reading():
    return {
        "temperature": round(np.random.normal(70, 5), 2),
        "vibration": round(np.random.normal(4, 1), 2),
        "pressure": round(np.random.normal(100, 10), 2),
        "rpm": round(np.random.normal(1500, 100), 2),
        "current": round(np.random.normal(10, 2), 2)
    }

# Initialize dashboard history
if "history" not in st.session_state:
    st.session_state.history = []

if "current_reading" not in st.session_state:
    st.session_state.current_reading = generate_reading()

# Button for new sensor reading
if st.button("Generate New Sensor Reading"):
    st.session_state.current_reading = generate_reading()

    st.session_state.history.append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        **st.session_state.current_reading
    })

# Current sensor readings
reading = st.session_state.current_reading

# Prepare input for model
input_data = pd.DataFrame([reading])

# Predict failure probability
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

# Machine status
if probability >= threshold:
    status = "WARNING"
else:
    status = "NORMAL"

# Status section
st.subheader("Machine Status")

if status == "WARNING":
    st.error("⚠️ WARNING: High failure risk detected!")
else:
    st.success("✅ Machine operating normally")

# Sensor metrics
st.subheader("Current Sensor Readings")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Temperature", f"{reading['temperature']} °C")
col2.metric("Vibration", f"{reading['vibration']}")
col3.metric("Pressure", f"{reading['pressure']} ")
col4.metric("RPM", f"{reading['rpm']}")
col5.metric("Current", f"{reading['current']} A")

# Failure probability
st.subheader("Failure Probability")

st.progress(int(probability * 100))
st.metric("Predicted Failure Risk", f"{probability * 100:.2f}%")

if probability >= threshold:
    st.warning(f"Alert triggered! Risk is above {threshold * 100:.0f}% threshold.")

# Sensor history
st.subheader("Sensor History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)

    st.line_chart(
        history_df.set_index("Time")[
            ["temperature", "vibration", "pressure", "rpm", "current"]
        ]
    )

    st.dataframe(history_df, use_container_width=True)
else:
    st.info("Click 'Generate New Sensor Reading' to begin collecting readings.")

# Project note
st.caption(
    "Prototype dashboard using simulated sensor data. "
    "Predictions are for demonstration and are not validated for real industrial use."
)
