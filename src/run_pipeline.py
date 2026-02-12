import os
from generate_data import generate_supply_chain_data
from train_model import train_delay_prediction_model


def run_pipeline():
    print("🚀 Running Full Supply Chain Pipeline...")

    if not os.path.exists("data/supply_chain_data.csv"):
        print("⚠️ Dataset not found. Generating new dataset...")
        generate_supply_chain_data()

    train_delay_prediction_model()

    print("✅ Pipeline completed successfully!")


if __name__ == "__main__":
    run_pipeline()
