import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import os

# ==============================
# 1. Load data
# ==============================
df = pd.read_csv("data/raw/component_x.csv")
df['ds'] = pd.to_datetime(df['date'])
df['y'] = df['demand']

# ==============================
# 2. Scale demand values
# ==============================
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df['y'].values.reshape(-1, 1))

# ==============================
# 3. Prepare sliding window sequences
# ==============================
window = 30
X, y = [], []
for i in range(len(scaled) - window):
    X.append(scaled[i:i + window])
    y.append(scaled[i + window])
X, y = np.array(X), np.array(y)

# ==============================
# 4. Train-test split
# ==============================
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ==============================
# 5. Build improved CNN-LSTM model
# ==============================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.LSTM(64, activation='tanh', return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, activation='tanh'),
    tf.keras.layers.Dense(1)
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mse')

# ==============================
# 6. Callbacks: EarlyStopping + LR Scheduler
# ==============================
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)
lr_schedule = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    verbose=1
)

# ==============================
# 7. Train model
# ==============================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop, lr_schedule],
    verbose=1
)

# ==============================
# 8. Evaluate on test set
# ==============================
y_pred_scaled = model.predict(X_test, verbose=0)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_true = scaler.inverse_transform(y_test)

# --- Compute metrics ---
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = mean_absolute_percentage_error(y_true, y_pred) * 100
r2 = r2_score(y_true, y_pred)
smape = 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred)))
bias = np.mean(y_pred - y_true)
corr = np.corrcoef(y_true.flatten(), y_pred.flatten())[0, 1]
mase = mae / np.mean(np.abs(np.diff(y_true, axis=0)))
rmsle = np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))

print("\n📊 Improved LSTM Test Set Performance Metrics:")
print(f"MAE   : {mae:.3f}")
print(f"RMSE  : {rmse:.3f}")
print(f"MAPE  : {mape:.3f}%")
print(f"SMAPE : {smape:.3f}%")
print(f"MASE  : {mase:.3f}")
print(f"RMSLE : {rmsle:.3f}")
print(f"Bias  : {bias:.3f}")
print(f"Corr  : {corr:.3f}")
print(f"R²    : {r2:.3f}")

# ==============================
# 9. Visualize training history
# ==============================
plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.show()

# ==============================
# 10. Plot actual vs predicted
# ==============================
plt.figure(figsize=(10,5))
test_dates = df['ds'].iloc[split + window:]
plt.plot(test_dates, y_true, label='Actual')
plt.plot(test_dates, y_pred, label='Predicted', linestyle='--')
plt.title("Improved LSTM Test Set - Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Demand")
plt.legend()
plt.tight_layout()
plt.show()

# Residuals
residuals = y_true - y_pred
plt.figure(figsize=(8,4))
plt.hist(residuals, bins=30, color='gray', edgecolor='black')
plt.title("Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ==============================
# 11. Forecast next 90 days
# ==============================
forecast_horizon = 90
last_window = scaled[-window:]
forecast_scaled = []

for _ in range(forecast_horizon):
    pred = model.predict(last_window.reshape(1, window, 1), verbose=0)
    forecast_scaled.append(pred[0, 0])
    last_window = np.append(last_window[1:], pred).reshape(window, 1)

forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1))
forecast_dates = pd.date_range(df['ds'].iloc[-1] + pd.Timedelta(days=1),
                               periods=forecast_horizon, freq='D')

# ==============================
# XAI: SHAP GradientExplainer (auto-sized)
# ==============================
import shap
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# pick safe sizes depending on dataset length
n_background = min(50, X_train.shape[0])
n_sample = min(200, X_test.shape[0])

background = X_train[np.random.choice(X_train.shape[0], n_background, replace=False)]
test_sample = X_test[np.random.choice(X_test.shape[0], n_sample, replace=False)]

# build explainer (works on TF ≥2.10)
explainer = shap.GradientExplainer(model, background)
shap_values = explainer.shap_values(test_sample)

# squeeze unnecessary dimension
shap_values = np.array(shap_values).squeeze(-1)

# Ensure shap_values is a NumPy array
if isinstance(shap_values, list):
    shap_values = np.array(shap_values)

# Remove extra dimensions if needed
shap_values = np.squeeze(shap_values)

# Handle case where it's 3D: (samples, timesteps, 1)
if shap_values.ndim == 3:
    shap_values = shap_values[..., 0]

# Compute mean absolute SHAP per lag
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

plt.figure(figsize=(10,4))
plt.bar(np.arange(1, len(mean_abs_shap)+1), mean_abs_shap, color='teal')
plt.title("Average SHAP Importance per Lagged Day (GradientExplainer)")
plt.xlabel("Days ago (1 = oldest, 30 = most recent)")
plt.ylabel("Mean |SHAP| value")
plt.tight_layout()
plt.show()

plt.title("Average SHAP Importance per Lagged Day (GradientExplainer)")
plt.xlabel("Days ago (1 = oldest, 30 = most recent)")
plt.ylabel("Mean |SHAP| value")
plt.tight_layout()
plt.show()

# --- Optional global summary plot ---
shap.summary_plot(
    shap_values,
    features=test_sample.squeeze(-1),
    feature_names=[f"t-{i}" for i in range(window, 0, -1)],
    plot_type="bar"
)



# ==============================
# 12. Plot forecast with shading for future
# ==============================
plt.figure(figsize=(10,5))
plt.plot(df['ds'], df['y'], label='Historical')
plt.plot(forecast_dates, forecast, label='90-Day Forecast', linestyle='--')
plt.axvspan(df['ds'].iloc[-1], forecast_dates[-1], color='orange', alpha=0.1)
plt.title("LSTM 90-Day Forecast - Component X")
plt.xlabel("Date")
plt.ylabel("Demand")
plt.legend()
plt.tight_layout()
plt.show()

# ==============================
# 13. Save forecast
# ==============================
os.makedirs("data/forecast", exist_ok=True)
pd.DataFrame({
    'date': forecast_dates,
    'predicted_demand': forecast.flatten()
}).to_csv("data/forecast/lstm_forecast_90day_metrics.csv", index=False)

print("✅ LSTM 90-Day forecast saved with metrics to data/forecast/lstm_forecast_90day_metrics.csv")
