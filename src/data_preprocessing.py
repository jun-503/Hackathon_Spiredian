import pandas as pd
import numpy as np

def generate_sample_data(n_products=3, n_days=365):
    dates = pd.date_range("2024-01-01", periods=n_days)
    data = []
    for i in range(n_products):
        base = np.random.randint(50, 150)
        demand = base + np.random.normal(0, 15, n_days).cumsum()
        data.append(pd.DataFrame({
            "date": dates,
            "product_id": f"P{i+1}",
            "demand": np.maximum(demand, 0)
        }))
    return pd.concat(data, ignore_index=True)
