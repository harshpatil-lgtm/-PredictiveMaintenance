
import numpy as np
import pandas as pd
import time
from datetime import datetime

def generate_sensor_data(num_samples=1000):

    data = []

    for i in range(num_samples):

        temperature = np.random.normal(70, 5)
        vibration = np.random.normal(4, 1)
        pressure = np.random.normal(100, 10)
        rpm = np.random.normal(1500, 100)
        current = np.random.normal(10, 2)

        failure = 0

        # Simulate abnormal machine conditions
        if temperature > 85 or vibration > 7 or pressure < 75:
            failure = 1

        data.append({
            "timestamp": datetime.now(),
            "temperature": temperature,
            "vibration": vibration,
            "pressure": pressure,
            "rpm": rpm,
            "current": current,
            "failure": failure
        })

    df = pd.DataFrame(data)

    return df


if __name__ == "__main__":

    print("Generating sensor data...")

    sensor_data = generate_sensor_data(1000)

    sensor_data.to_csv("data/sensor_data.csv", index=False)

    print("Sensor data generated successfully!")
    print(sensor_data.head())
    print("\nTotal records:", len(sensor_data))
    print("Failure records:", sensor_data["failure"].sum())
