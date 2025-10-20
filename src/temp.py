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
# 13. EOQ + RL Inventory Optimization (requires gym, stable-baselines3)
# ==============================
import math
import gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Try imports for stable-baselines3
try:
    from stable_baselines3 import PPO
except Exception as e:
    raise ImportError("stable-baselines3 not installed. Run: pip install stable-baselines3[extra] torch") from e

# ---- PARAMETERS (tune these to your business) ----
ORDER_COST = 50.0       # fixed cost per order placed (K)
HOLDING_COST = 0.5      # holding cost per unit per day (h)
SHORTAGE_COST = 5.0     # penalty per unit of unmet demand (stockout cost)
MAX_ORDER = 200         # maximum units the agent can order in one action
INITIAL_INVENTORY = 100 # starting inventory level
MAX_INV = 2000          # max inventory for observation clipping

# Ensure forecast exists: (forecast: array (H,1), forecast_dates)
# If your forecast is shape (H,) convert to (H,1)
forecast_arr = np.array(forecast).reshape(-1)  # shape (H,)
H = len(forecast_arr)

# ---- EOQ baseline (annualize forecast over 365 days for formula) ----
# Use mean daily demand * 365 as annual demand (or sum forecast scaled)
mean_daily = float(np.mean(forecast_arr))
annual_demand = mean_daily * 365.0
EOQ = math.sqrt((2 * annual_demand * ORDER_COST) / HOLDING_COST)
print(f"\n📦 EOQ Suggestion: {EOQ:.2f} units (annualized)")

# ---- Define Gym Environment ----
class InventoryEnv(gym.Env):
    """
    Simple inventory environment driven by deterministic forecast (can be made stochastic).
    State: [inventory_level_normalized, day_of_week_sin, day_of_week_cos, remaining_forecast_norm]
    Action: discrete bucketed order quantity (0..MAX_ORDER)
    Reward: negative of (holding_cost + shortage_cost + ordering_cost)
    """
    def __init__(self, forecast, dates=None,
                 holding_cost=HOLDING_COST, shortage_cost=SHORTAGE_COST, order_cost=ORDER_COST,
                 max_order=MAX_ORDER, max_inv=MAX_INV, initial_inventory=INITIAL_INVENTORY):
        super().__init__()
        self.forecast = np.array(forecast).astype(float)  # daily demand sequence
        self.dates = dates
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        self.order_cost = order_cost
        self.max_order = int(max_order)
        self.max_inv = int(max_inv)
        self.initial_inventory = int(initial_inventory)

        # Discrete action: order quantity from 0..max_order (step 1)
        self.action_space = gym.spaces.Discrete(self.max_order + 1)

        # Observation: [inventory (0..max_inv), demand_today, day_of_week_sin, day_of_week_cos, day_index_remain_norm]
        low = np.array([0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32)
        high = np.array([self.max_inv, np.max(self.forecast) * 2.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        self.reset()

    def reset(self):
        self.t = 0
        self.inventory = float(self.initial_inventory)
        self.done = False
        self.total_cost = 0.0
        self.cumulative_unmet = 0.0
        return self._get_obs()

    def _get_obs(self):
        day = self.t
        demand = float(self.forecast[day])
        dow = 0
        if self.dates is not None:
            dow = self.dates[day].dayofweek
        # cyc encoding
        dow_sin = np.sin(2 * np.pi * dow / 7.0)
        dow_cos = np.cos(2 * np.pi * dow / 7.0)
        remain_norm = (len(self.forecast) - day) / len(self.forecast)
        obs = np.array([
            np.clip(self.inventory, 0.0, self.max_inv),
            demand,
            dow_sin,
            dow_cos,
            remain_norm
        ], dtype=np.float32)
        return obs

    def step(self, action):
        # action: order quantity (discrete)
        order_qty = float(action)  # 0..max_order
        # place order instantaneously (no lead time). If you need lead times, buffer this.
        if order_qty > 0:
            self.inventory += order_qty
            order_cost = self.order_cost
        else:
            order_cost = 0.0

        demand = float(self.forecast[self.t])
        unmet = max(0.0, demand - self.inventory)
        served = min(demand, self.inventory)
        self.inventory = max(0.0, self.inventory - demand)

        holding = self.holding_cost * self.inventory
        shortage = self.shortage_cost * unmet
        cost = holding + shortage + order_cost

        reward = -cost  # agent maximizes reward (we minimize cost)
        self.total_cost += cost
        self.cumulative_unmet += unmet

        self.t += 1
        self.done = (self.t >= len(self.forecast))
        obs = self._get_obs() if not self.done else np.zeros(self.observation_space.shape, dtype=np.float32)
        info = {'cost': cost, 'unmet': unmet, 'inventory': self.inventory, 'order': order_qty}
        return obs, reward, self.done, info

# ---- Instantiate env with forecast and dates ----
env = InventoryEnv(forecast_arr, dates=pd.to_datetime(forecast_dates),
                   holding_cost=HOLDING_COST, shortage_cost=SHORTAGE_COST, order_cost=ORDER_COST,
                   max_order=MAX_ORDER, max_inv=MAX_INV, initial_inventory=INITIAL_INVENTORY)

# ---- Train PPO agent ----
model_rl = PPO("MlpPolicy", env, verbose=1)
# total_timesteps can be increased for better policies; start small if experimenting
model_rl.learn(total_timesteps=20_000)

# ---- Simulate learned policy ----
obs = env.reset()
sim_orders = []
sim_inventory = []
sim_unmet = []
sim_costs = []
sim_rewards = []

for day in range(H):
    action, _ = model_rl.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    sim_orders.append(info['order'])
    sim_inventory.append(info['inventory'])
    sim_unmet.append(info['unmet'])
    sim_costs.append(info['cost'])
    sim_rewards.append(reward)
    if done:
        break

# ---- Save simulation results ----
sim_df = pd.DataFrame({
    'date': forecast_dates[:len(sim_orders)],
    'forecast_demand': forecast_arr[:len(sim_orders)],
    'order_qty': sim_orders,
    'ending_inventory': sim_inventory,
    'unmet_demand': sim_unmet,
    'daily_cost': sim_costs
})
os.makedirs("data/optimization", exist_ok=True)
sim_df.to_csv("data/optimization/rl_inventory_simulation.csv", index=False)
print("✅ RL inventory simulation saved to data/optimization/rl_inventory_simulation.csv")

# ---- Plot simulation outputs ----
plt.figure(figsize=(12,5))
plt.plot(sim_df['date'], sim_df['forecast_demand'], label='Forecast Demand')
plt.plot(sim_df['date'], sim_df['ending_inventory'], label='Ending Inventory')
plt.bar(sim_df['date'], sim_df['order_qty'], alpha=0.3, label='Orders (qty)')
plt.title("RL Inventory Simulation: Inventory, Orders, Demand")
plt.xlabel("Date")
plt.ylabel("Units")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,4))
plt.plot(sim_df['date'], sim_df['daily_cost'].cumsum(), label='Cumulative Cost')
plt.title("Cumulative Cost Over Simulation")
plt.xlabel("Date")
plt.ylabel("Cost")
plt.legend()
plt.tight_layout()
plt.show()

# ---- Reporting summary ----
print(f"\nSimulation summary (90-day): Total cost={sim_df['daily_cost'].sum():.2f}, Total unmet={sim_df['unmet_demand'].sum():.2f}")
print(f"Average daily cost: {sim_df['daily_cost'].mean():.2f}")
print("First 5 simulation rows:")
print(sim_df.head())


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
