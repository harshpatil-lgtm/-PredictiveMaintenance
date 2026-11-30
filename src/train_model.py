import pandas as pd
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Loading sensor data...")

# Load the existing sensor dataset
df = pd.read_csv("data/sensor_data.csv")

# Select sensor features
features = [
    "temperature",
    "vibration",
    "pressure",
    "rpm",
    "current"
]

X = df[features]
y = df["failure"]

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Failure records:", int(y.sum()))
print("Normal records:", int((y == 0).sum()))

print("\nPreparing training data...")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Random Forest model...")

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

# Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Save the trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/failure_model.pkl")

print("\nModel saved successfully!")
