from prophet import Prophet
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from prophet.diagnostics import cross_validation, performance_metrics

# ==============================
# 1. Load and prepare data
# ==============================
df = pd.read_csv("data/raw/component_x.csv")
df_prophet = df.rename(columns={"date": "ds", "demand": "y"})
df_prophet["ds"] = pd.to_datetime(df_prophet["ds"])

# ==============================
# 2. Split into train/test
# ==============================
test_period = 30  # last 30 days as holdout
train_df = df_prophet[:-test_period]
test_df  = df_prophet[-test_period:]

# ==============================
# 3. Initialize and train model
# ==============================
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
)
model.fit(train_df)

# ==============================
# 4. Make forecast for both train + test
# ==============================
future = model.make_future_dataframe(periods=test_period)
forecast = model.predict(future)

# ==============================
# 5. Merge actuals and predictions
# ==============================
merged = pd.merge(df_prophet, forecast[["ds", "yhat"]], on="ds", how="left")

# ==============================
# 6. Compute metrics
# ==============================
def safe_mape(y_true, y_pred):
    y_true_safe = np.where(y_true == 0, 1e-8, y_true)  # avoid division by zero
    return np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100

# Metrics on training data
train_metrics = merged.iloc[:-test_period]
mae_train = mean_absolute_error(train_metrics["y"], train_metrics["yhat"])
rmse_train = np.sqrt(mean_squared_error(train_metrics["y"], train_metrics["yhat"]))
mape_train = safe_mape(train_metrics["y"], train_metrics["yhat"])
r2_train = r2_score(train_metrics["y"], train_metrics["yhat"])

# Metrics on holdout test data
test_metrics = merged.iloc[-test_period:]
mae_test = mean_absolute_error(test_metrics["y"], test_metrics["yhat"])
rmse_test = np.sqrt(mean_squared_error(test_metrics["y"], test_metrics["yhat"]))
mape_test = safe_mape(test_metrics["y"], test_metrics["yhat"])
r2_test = r2_score(test_metrics["y"], test_metrics["yhat"])

print("\n📊 Model Evaluation Metrics (Training):")
print(f"MAE: {mae_train:.2f}, RMSE: {rmse_train:.2f}, MAPE: {mape_train:.2f}%, R²: {r2_train:.3f}")

print("\n📊 Model Evaluation Metrics (Holdout Test):")
print(f"MAE: {mae_test:.2f}, RMSE: {rmse_test:.2f}, MAPE: {mape_test:.2f}%, R²: {r2_test:.3f}")

# ==============================
# 7. Optional: Prophet cross-validation
# ==============================
# cv_results = cross_validation(model, initial='365 days', period='30 days', horizon='30 days')
# perf = performance_metrics(cv_results)
# print("\n📊 Prophet Cross-Validation Metrics:")
# print(perf.head())

# ==============================
# 8. Visualization
# ==============================
# Forecast plot
fig1 = model.plot(forecast)
plt.title("Prophet Forecast - Component X Demand", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Demand")
plt.tight_layout()
plt.show()

# Actual vs Predicted comparison
plt.figure(figsize=(10,5))
plt.plot(merged["ds"], merged["y"], label="Actual Demand", color="black", linewidth=2)
plt.plot(merged["ds"], merged["yhat"], label="Predicted Demand", color="royalblue", linestyle="--", linewidth=2)
plt.axvline(df_prophet["ds"].iloc[-test_period], color='red', linestyle='--', label='Test Start')
plt.title("Actual vs Predicted Demand")
plt.xlabel("Date")
plt.ylabel("Units")
plt.legend()
plt.tight_layout()
plt.show()

# Residuals
merged["residual"] = merged["y"] - merged["yhat"]
plt.figure(figsize=(10,5))
plt.plot(merged["ds"], merged["residual"], color="tomato")
plt.axhline(0, color="black", linestyle="--")
plt.title("Residuals Over Time (y - yhat)")
plt.xlabel("Date")
plt.ylabel("Residual Error")
plt.tight_layout()
plt.show()

# ==============================
# 9. Save forecast
# ==============================
os.makedirs("data/forecast", exist_ok=True)
forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(
    "data/forecast/prophet_forecast.csv", index=False
)

print("\n✅ Prophet forecast saved to data/forecast/prophet_forecast.csv")
