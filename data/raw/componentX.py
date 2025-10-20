import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Make directories if not exist
os.makedirs("data/raw", exist_ok=True)

# Generate 1 year of dates
dates = pd.date_range(start="2023-01-01", end="2023-12-31")

np.random.seed(42)

# Simulate variables
demand = np.round(150 + 20*np.sin(np.linspace(0, 6*np.pi, len(dates))) + np.random.normal(0, 10, len(dates)), 0)
inventory_level = np.maximum(1000 - np.cumsum(demand - np.mean(demand)) + 1200, 0)
seasonality = np.round(1 + 0.2*np.sin(2*np.pi*dates.dayofyear/365), 2)
economic_indicator = np.round(100 + np.random.normal(0, 1.5, len(dates)), 1)

# Static variables
unit_cost = 25.50
holding_cost = 0.02
shortage_cost = 5.00
ordering_cost = 50.00
lead_time = 7
supplier_reliability = 0.95
production_schedule = np.random.choice(["Normal", "Peak", "Reduced"], len(dates), p=[0.7, 0.2, 0.1])
promotional_activity = np.random.choice(["None", "Active", "Planned"], len(dates), p=[0.7, 0.2, 0.1])

# Create dataframe
df = pd.DataFrame({
    "date": dates,
    "product_id": "Component_X",
    "demand": demand.astype(int),
    "inventory_level": inventory_level.astype(int),
    "unit_cost": unit_cost,
    "holding_cost": holding_cost,
    "shortage_cost": shortage_cost,
    "ordering_cost": ordering_cost,
    "lead_time": lead_time,
    "seasonality": seasonality,
    "economic_indicator": economic_indicator,
    "production_schedule": production_schedule,
    "promotional_activity": promotional_activity,
    "supplier_reliability": supplier_reliability
})

# Save to CSV
df.to_csv("data/raw/component_x.csv", index=False)
print("✅ Dataset saved to data/raw/component_x.csv")
print(df.head())
