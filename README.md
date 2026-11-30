# Predictive Maintenance Dashboard with Real-Time Alerts

## 1. Project Overview

The Predictive Maintenance Dashboard is a student project that uses Machine Learning to monitor machine sensor readings and estimate the possibility of machine failure.

The project generates simulated sensor data, trains a Random Forest classification model, and displays sensor values and failure risk through a Streamlit dashboard.

The dashboard also provides a warning when the predicted failure risk exceeds a selected threshold.

## 2. Objectives

- Monitor machine sensor readings.
- Generate simulated sensor data.
- Predict possible machine failure using Machine Learning.
- Display failure probability.
- Provide alerts based on a risk threshold.
- Visualize sensor history.
- Deploy the application using Docker.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Docker
- Docker Compose

## 4. Sensor Metrics

The system uses five simulated sensor metrics:

| Sensor | Description |
|---|---|
| Temperature | Machine temperature |
| Vibration | Machine vibration level |
| Pressure | Machine pressure |
| RPM | Revolutions per minute |
| Current | Electrical current |

## 5. Machine Learning Model

The project uses a Random Forest Classifier.

The model is trained using simulated sensor data and predicts two classes:

- 0 – Normal operation
- 1 – Possible failure

The model also calculates a failure probability.

The dashboard uses a configurable threshold. The default threshold is 70%.

If the predicted risk reaches or exceeds the threshold, the dashboard displays a warning.

## 6. Project Structure

```text
PredictiveMaintenance/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── sensor_data.csv
│
├── models/
│   └── failure_model.pkl
│
├── src/
│   ├── sensor_simulator.py
│   ├── train_model.py
│   └── predict.py
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
└── README.md
