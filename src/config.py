import os

DATA_PATH = "data/supply_chain_data.csv"
MODEL_PATH = "models/delay_risk_model.pkl"
SCALER_PATH = "models/scaler.pkl"
OUTPUT_PATH = "outputs/model_report.txt"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
