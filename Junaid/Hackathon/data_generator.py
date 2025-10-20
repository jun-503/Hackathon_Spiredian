import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_forecast_data(region, component):
    """Generate 90-day forecast data based on region and component"""
    
    # Region-specific multipliers
    region_params = {
        'Karachi': {'demand': 1.5, 'accuracy': 0.95, 'holding': 1.2, 'stockout': 0.8},
        'Lahore': {'demand': 1.0, 'accuracy': 0.78, 'holding': 1.0, 'stockout': 1.5},
        'Islamabad': {'demand': 0.7, 'accuracy': 0.88, 'holding': 1.1, 'stockout': 1.0},
        'Peshawar': {'demand': 0.5, 'accuracy': 0.65, 'holding': 0.9, 'stockout': 2.0}
    }
    
    # Component-specific multipliers
    component_params = {
        'Component X': 1.0,
        'Component Y': 1.3,
        'Component Z': 0.8
    }
    
    region_mult = region_params[region]
    comp_mult = component_params[component]
    base_demand = 100 * region_mult['demand'] * comp_mult
    
    # Generate dates
    start_date = datetime.now() - timedelta(days=30)
    dates = [start_date + timedelta(days=i) for i in range(120)]
    
    data = []
    for i, date in enumerate(dates):
        # Add trend and seasonality
        trend = i * 0.5
        seasonality = 20 * np.sin(2 * np.pi * i / 30)
        noise = np.random.normal(0, 10)
        
        actual_demand = base_demand + trend + seasonality + noise
        actual_demand = max(0, actual_demand)
        
        # Predicted with accuracy
        error = np.random.normal(0, (1 - region_mult['accuracy']) * 20)
        predicted_demand = actual_demand + error
        
        # Confidence intervals
        lower_bound = predicted_demand * 0.85
        upper_bound = predicted_demand * 1.15
        
        # First 30 days have actual data, rest is forecast
        data.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Day': date.strftime('%b %d'),
            'Actual': round(actual_demand) if i < 30 else None,
            'Predicted': round(predicted_demand),
            'Lower_Bound': round(lower_bound),
            'Upper_Bound': round(upper_bound)
        })
    
    return pd.DataFrame(data), region_mult['accuracy']

def generate_regional_data(component):
    """Generate comparison data for all regions"""
    regions = ['Karachi', 'Lahore', 'Islamabad', 'Peshawar']
    region_accuracies = {
        'Karachi': 95,
        'Lahore': 78,
        'Islamabad': 88,
        'Peshawar': 65
    }
    
    component_mult = {'Component X': 1.0, 'Component Y': 1.3, 'Component Z': 0.8}
    
    data = []
    for region in regions:
        base_demand = 100 * component_mult[component]
        if region == 'Karachi':
            base_demand *= 1.5
        elif region == 'Lahore':
            base_demand *= 1.0
        elif region == 'Islamabad':
            base_demand *= 0.7
        else:
            base_demand *= 0.5
            
        data.append({
            'Region': region,
            'Accuracy': region_accuracies[region],
            'Demand': round(base_demand)
        })
    
    return pd.DataFrame(data)

def generate_cost_data(region, component):
    """Generate cost breakdown data"""
    region_params = {
        'Karachi': {'holding': 1.2, 'stockout': 0.8},
        'Lahore': {'holding': 1.0, 'stockout': 1.5},
        'Islamabad': {'holding': 1.1, 'stockout': 1.0},
        'Peshawar': {'holding': 0.9, 'stockout': 2.0}
    }
    
    component_mult = {'Component X': 1.0, 'Component Y': 1.3, 'Component Z': 0.8}
    
    region_mult = region_params[region]
    comp_mult = component_mult[component]
    
    costs = {
        'Cost Type': ['Holding Costs', 'Stockout Costs', 'Transport', 'Others'],
        'Amount': [
            round(3500 * region_mult['holding'] * comp_mult),
            round(2000 * region_mult['stockout'] * comp_mult),
            round(2800 * comp_mult),
            round(2200 * comp_mult)
        ]
    }
    
    return pd.DataFrame(costs)

def calculate_metrics(region, component, accuracy):
    """Calculate KPI metrics"""
    _, costs_df = generate_cost_data(region, component), generate_cost_data(region, component)
    total_cost = costs_df['Amount'].sum()
    savings = round(total_cost * 0.67)
    
    # Determine risk level
    if accuracy > 0.85:
        risk = "Low"
        risk_pct = 2.1
    elif accuracy > 0.70:
        risk = "Medium"
        risk_pct = 8.5
    else:
        risk = "High"
        risk_pct = 15.2
    
    return {
        'total_cost': total_cost,
        'savings': savings,
        'accuracy': round(accuracy * 100, 1),
        'mape': round((1 - accuracy) * 100, 1),
        'risk': risk,
        'risk_pct': risk_pct
    }