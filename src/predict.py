import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/failure_model.pkl")

# Sensor input
temperature = float(input("Enter temperature: "))
vibration = float(input("Enter vibration: "))
pressure = float(input("Enter pressure: "))
rpm = float(input("Enter RPM: "))
current = float(input("Enter current: "))

# Create input data
data = pd.DataFrame([{
    "temperature": temperature,
    "vibration": vibration,
    "pressure": pressure,
    "rpm": rpm,
    "current": current
}])

# Predict failure
prediction = model.predict(data)[0]

# Calculate failure probability
probability = model.predict_proba(data)[0][1]

print("\nPrediction Result")

if prediction == 1:
    print("Warning: Possible machine failure!")
else:
    print("Machine status: Normal")

print("Failure probability:", round(probability * 100, 2), "%")

# Alert threshold
if probability >= 0.70:
    print("ALERT: Failure probability exceeds 70%!")
