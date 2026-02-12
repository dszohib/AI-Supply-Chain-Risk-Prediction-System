import joblib
import pandas as pd

from config import MODEL_PATH, SCALER_PATH
from preprocess import preprocess_data


def predict_delay_risk(input_data: dict):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = pd.DataFrame([input_data])

    df = preprocess_data(df)

    X_scaled = scaler.transform(df)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    return prediction, probability


if __name__ == "__main__":
    sample_input = {
        "date": "2026-01-22",
        "shipment_distance": 4000,
        "supplier_rating": 2.0,
        "warehouse_stock": 20,
        "transportation_cost": 30000,
        "order_quantity": 500
    }

    pred, prob = predict_delay_risk(sample_input)

    print("Prediction (0=No Delay Risk, 1=Delay Risk):", pred)
    print("Probability of Delay Risk:", round(prob, 3))
