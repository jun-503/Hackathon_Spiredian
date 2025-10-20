
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
from src.data_preprocessing import generate_sample_data
from src.forecasting import DemandForecaster
from src.optimization import InventoryOptimizer

st.title("📦 Smart Inventory Management System")

data = generate_sample_data()
st.write("### Historical Demand Data", data.head())

forecaster = DemandForecaster()
models = forecaster.train_prophet(data)
forecast = forecaster.forecast(models, periods=30)

optimizer = InventoryOptimizer()
results = optimizer.optimize(data)
st.write("### Optimization Results", results)
