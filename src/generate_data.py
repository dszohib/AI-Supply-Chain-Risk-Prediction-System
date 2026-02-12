import pandas as pd
import os
import random
from datetime import datetime, timedelta

def generate_supply_chain_data():
    os.makedirs("data", exist_ok=True)

    rows = []
    start_date = datetime(2025, 1, 1)

    for i in range(1000):
        date = start_date + timedelta(days=random.randint(0, 365))
        shipment_distance = random.randint(50, 5000)
        supplier_rating = round(random.uniform(1.0, 5.0), 1)
        warehouse_stock = random.randint(10, 500)
        transportation_cost = random.randint(1000, 50000)
        order_quantity = random.randint(1, 1000)

        delay_risk = 1 if (shipment_distance > 2500 or supplier_rating < 2.5 or warehouse_stock < 50) else 0

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "shipment_distance": shipment_distance,
            "supplier_rating": supplier_rating,
            "warehouse_stock": warehouse_stock,
            "transportation_cost": transportation_cost,
            "order_quantity": order_quantity,
            "delay_risk": delay_risk
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/supply_chain_data.csv", index=False)

    print("✅ Dataset created successfully at: data/supply_chain_data.csv")

if __name__ == "__main__":
    generate_supply_chain_data()
