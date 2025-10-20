import numpy as np
import pandas as pd

class InventoryOptimizer:
    def __init__(self, holding_cost=0.02, shortage_cost=5.0, ordering_cost=50, lead_time=7):
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        self.ordering_cost = ordering_cost
        self.lead_time = lead_time

    def optimize(self, forecast_df):
        results = []
        for pid, group in forecast_df.groupby("product_id"):
            avg_demand = group["yhat"].mean()
            eoq = np.sqrt((2 * avg_demand * self.ordering_cost) / self.holding_cost)
            reorder_point = avg_demand * self.lead_time
            results.append({
                "product_id": pid,
                "EOQ": round(eoq, 2),
                "ReorderPoint": round(reorder_point, 2)
            })
        return pd.DataFrame(results)
