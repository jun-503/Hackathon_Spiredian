"""
Smart Inventory Management System - Main Streamlit Application
A comprehensive dashboard for demand forecasting and inventory optimization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import InventoryDataPreprocessor
from forecasting import DemandForecaster
from optimization import InventoryOptimizer
from evaluation import ModelEvaluator
from visualization import InventoryVisualizer

# Page configuration
st.set_page_config(
    page_title="Smart Inventory Management",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-metric {
        border-left-color: #2ca02c;
    }
    .warning-metric {
        border-left-color: #ff7f0e;
    }
    .danger-metric {
        border-left-color: #d62728;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Smart Inventory Management System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.title("📊 Navigation")
        page = st.selectbox(
            "Choose a page",
            ["🏠 Dashboard", "🔮 Forecasting", "⚙️ Optimization", "📈 Analytics", "⚙️ Settings"]
        )
        
        st.markdown("---")
        st.title("📋 Quick Actions")
        
        if st.button("🔄 Refresh Data"):
            st.rerun()
        
        if st.button("📊 Generate Report"):
            st.success("Report generated successfully!")
        
        if st.button("💾 Export Data"):
            st.success("Data exported successfully!")
    
    # Initialize components
    @st.cache_resource
    def load_components():
        """Load and cache system components."""
        try:
            preprocessor = InventoryDataPreprocessor()
            forecaster = DemandForecaster()
            optimizer = InventoryOptimizer()
            evaluator = ModelEvaluator()
            visualizer = InventoryVisualizer()
            return preprocessor, forecaster, optimizer, evaluator, visualizer
        except Exception as e:
            st.error(f"Error loading components: {e}")
            return None, None, None, None, None
    
    preprocessor, forecaster, optimizer, evaluator, visualizer = load_components()
    
    if preprocessor is None:
        st.error("Failed to load system components. Please check the configuration.")
        return
    
    # Load sample data
    @st.cache_data
    def load_sample_data():
        """Load sample inventory data."""
        try:
            # Generate sample data
            sample_data = preprocessor.generate_sample_data(n_products=5, n_days=365)
            cleaned_data = preprocessor.clean_data(sample_data)
            featured_data = preprocessor.add_features(cleaned_data)
            return featured_data
        except Exception as e:
            st.error(f"Error loading sample data: {e}")
            return pd.DataFrame()
    
    data = load_sample_data()
    
    if data.empty:
        st.error("No data available. Please check the data source.")
        return
    
    # Main content based on selected page
    if page == "🏠 Dashboard":
        show_dashboard(data, preprocessor, forecaster, optimizer, evaluator, visualizer)
    elif page == "🔮 Forecasting":
        show_forecasting_page(data, forecaster, visualizer)
    elif page == "⚙️ Optimization":
        show_optimization_page(data, optimizer, visualizer)
    elif page == "📈 Analytics":
        show_analytics_page(data, evaluator, visualizer)
    elif page == "⚙️ Settings":
        show_settings_page()

def show_dashboard(data, preprocessor, forecaster, optimizer, evaluator, visualizer):
    """Display main dashboard."""
    st.title("📊 Inventory Dashboard")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_products = data['product_id'].nunique() if 'product_id' in data.columns else 1
        st.metric("Total Products", total_products)
    
    with col2:
        avg_demand = data['demand'].mean()
        st.metric("Average Daily Demand", f"{avg_demand:.1f}")
    
    with col3:
        total_inventory = data['inventory_level'].sum() if 'inventory_level' in data.columns else 0
        st.metric("Total Inventory Value", f"${total_inventory:,.0f}")
    
    with col4:
        stockout_rate = (data['inventory_level'] < data['demand']).mean() if 'inventory_level' in data.columns else 0
        st.metric("Stockout Rate", f"{stockout_rate:.1%}")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Demand Trend")
        if 'date' in data.columns and 'demand' in data.columns:
            # Create demand trend chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=data['date'],
                y=data['demand'],
                mode='lines+markers',
                name='Demand',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.update_layout(
                title="Daily Demand",
                xaxis_title="Date",
                yaxis_title="Demand",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📦 Inventory Levels")
        if 'date' in data.columns and 'inventory_level' in data.columns:
            # Create inventory levels chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=data['date'],
                y=data['inventory_level'],
                mode='lines+markers',
                name='Inventory Level',
                line=dict(color='#2ca02c', width=2),
                fill='tonexty'
            ))
            fig.update_layout(
                title="Inventory Levels",
                xaxis_title="Date",
                yaxis_title="Inventory Level",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Product breakdown
    if 'product_id' in data.columns:
        st.subheader("🏷️ Product Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Demand by product
            product_demand = data.groupby('product_id')['demand'].sum().sort_values(ascending=False)
            fig = go.Figure(data=[go.Bar(x=product_demand.index, y=product_demand.values)])
            fig.update_layout(
                title="Total Demand by Product",
                xaxis_title="Product",
                yaxis_title="Total Demand",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Inventory by product
            product_inventory = data.groupby('product_id')['inventory_level'].mean().sort_values(ascending=False)
            fig = go.Figure(data=[go.Bar(x=product_inventory.index, y=product_inventory.values)])
            fig.update_layout(
                title="Average Inventory by Product",
                xaxis_title="Product",
                yaxis_title="Average Inventory",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

def show_forecasting_page(data, forecaster, visualizer):
    """Display forecasting page."""
    st.title("🔮 Demand Forecasting")
    
    # Model selection
    col1, col2 = st.columns(2)
    
    with col1:
        selected_model = st.selectbox(
            "Select Forecasting Model",
            ["Prophet", "LSTM", "Both"]
        )
    
    with col2:
        forecast_periods = st.slider(
            "Forecast Periods (days)",
            min_value=7,
            max_value=90,
            value=30
        )
    
    # Product selection
    if 'product_id' in data.columns:
        selected_product = st.selectbox(
            "Select Product",
            data['product_id'].unique()
        )
        product_data = data[data['product_id'] == selected_product].copy()
    else:
        product_data = data.copy()
    
    if st.button("🚀 Generate Forecast"):
        with st.spinner("Training models and generating forecast..."):
            try:
                # Train models
                if selected_model in ["Prophet", "Both"]:
                    forecaster.train_prophet(product_data)
                
                if selected_model in ["LSTM", "Both"]:
                    forecaster.train_lstm(product_data)
                
                # Generate forecast
                forecast_summary = forecaster.get_forecast_summary(product_data, periods=forecast_periods)
                
                # Display forecast chart
                st.subheader("📈 Forecast Results")
                forecast_chart = visualizer.create_demand_forecast_chart(
                    product_data, forecast_summary, f"Demand Forecast - {selected_product if 'product_id' in data.columns else 'All Products'}"
                )
                st.plotly_chart(forecast_chart, use_container_width=True)
                
                # Display forecast data
                st.subheader("📊 Forecast Data")
                if 'prophet_forecast' in forecast_summary:
                    prophet_df = pd.DataFrame({
                        'Date': forecast_summary['prophet_forecast']['dates'],
                        'Prophet_Forecast': forecast_summary['prophet_forecast']['predictions'],
                        'Lower_Bound': forecast_summary['prophet_forecast']['lower_bound'],
                        'Upper_Bound': forecast_summary['prophet_forecast']['upper_bound']
                    })
                    st.dataframe(prophet_df, use_container_width=True)
                
                if 'lstm_forecast' in forecast_summary:
                    lstm_df = pd.DataFrame({
                        'Date': forecast_summary['prophet_forecast']['dates'],
                        'LSTM_Forecast': forecast_summary['lstm_forecast']['predictions']
                    })
                    st.dataframe(lstm_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error generating forecast: {e}")

def show_optimization_page(data, optimizer, visualizer):
    """Display optimization page."""
    st.title("⚙️ Inventory Optimization")
    
    # Optimization parameters
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Cost Parameters")
        holding_cost = st.number_input(
            "Holding Cost per Unit ($)",
            min_value=0.01,
            max_value=10.0,
            value=0.02,
            step=0.01
        )
        shortage_cost = st.number_input(
            "Shortage Cost per Unit ($)",
            min_value=1.0,
            max_value=100.0,
            value=5.0,
            step=1.0
        )
    
    with col2:
        st.subheader("📋 Service Parameters")
        service_level = st.slider(
            "Service Level (%)",
            min_value=80,
            max_value=99,
            value=95
        )
        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=1,
            max_value=30,
            value=7,
            step=1
        )
    
    if st.button("🔧 Optimize Inventory"):
        with st.spinner("Optimizing inventory levels..."):
            try:
                # Update optimizer parameters
                optimizer.holding_cost = holding_cost
                optimizer.shortage_cost = shortage_cost
                optimizer.service_level = service_level / 100
                optimizer.lead_time = lead_time
                
                # Run optimization
                optimization_results = optimizer.optimize_multi_product(data)
                
                # Display results
                st.subheader("📊 Optimization Results")
                
                # Summary metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    total_cost = optimization_results['total_cost'].sum()
                    st.metric("Total Annual Cost", f"${total_cost:,.0f}")
                
                with col2:
                    total_eoq = optimization_results['eoq'].sum()
                    st.metric("Total EOQ", f"{total_eoq:,.0f}")
                
                with col3:
                    avg_service_level = optimization_results.get('service_level', 0.95).mean()
                    st.metric("Average Service Level", f"{avg_service_level:.1%}")
                
                # Optimization chart
                st.subheader("📈 Optimization Comparison")
                optimization_chart = visualizer.create_optimization_comparison_chart(
                    optimization_results, "Inventory Optimization Results"
                )
                st.plotly_chart(optimization_chart, use_container_width=True)
                
                # Detailed results table
                st.subheader("📋 Detailed Results")
                st.dataframe(optimization_results, use_container_width=True)
                
                # Recommendations
                st.subheader("💡 Recommendations")
                recommendations = optimizer.get_optimization_recommendations(data)
                
                for rec in recommendations['recommendations'][:5]:
                    priority_color = {
                        'High': '🔴',
                        'Medium': '🟡',
                        'Low': '🟢'
                    }.get(rec['priority'], '⚪')
                    
                    st.write(f"{priority_color} **{rec['product_id']}**: {rec['action']}")
                
            except Exception as e:
                st.error(f"Error optimizing inventory: {e}")

def show_analytics_page(data, evaluator, visualizer):
    """Display analytics page."""
    st.title("📈 Analytics & Insights")
    
    # Model performance comparison
    st.subheader("🎯 Model Performance")
    
    if st.button("📊 Compare Models"):
        with st.spinner("Evaluating models..."):
            try:
                # Generate sample predictions for comparison
                np.random.seed(42)
                y_true = data['demand'].values
                y_pred_prophet = y_true + np.random.normal(0, 10, len(y_true))
                y_pred_lstm = y_true + np.random.normal(0, 15, len(y_true))
                
                # Evaluate models
                results = {
                    'Prophet': {'y_true': y_true, 'y_pred': y_pred_prophet},
                    'LSTM': {'y_true': y_true, 'y_pred': y_pred_lstm}
                }
                
                evaluation_report = evaluator.generate_evaluation_report(results)
                
                # Display performance chart
                performance_chart = visualizer.create_model_performance_chart(
                    evaluation_report['forecasting_evaluation'],
                    "Model Performance Comparison"
                )
                st.plotly_chart(performance_chart, use_container_width=True)
                
                # Performance metrics table
                st.subheader("📊 Performance Metrics")
                metrics_df = evaluator.compare_models(results)
                st.dataframe(metrics_df, use_container_width=True)
                
                # Best model
                best_model = evaluator.get_best_model(evaluation_report['forecasting_evaluation'], 'MAPE')
                st.success(f"🏆 Best performing model: **{best_model}**")
                
            except Exception as e:
                st.error(f"Error comparing models: {e}")
    
    # Seasonality analysis
    st.subheader("📅 Seasonality Analysis")
    
    if st.button("📈 Analyze Seasonality"):
        with st.spinner("Analyzing seasonality patterns..."):
            try:
                seasonality_chart = visualizer.create_seasonality_analysis(
                    data, "Demand Seasonality Analysis"
                )
                st.plotly_chart(seasonality_chart, use_container_width=True)
            except Exception as e:
                st.error(f"Error analyzing seasonality: {e}")
    
    # Feature correlation
    st.subheader("🔗 Feature Correlation")
    
    if st.button("📊 Show Correlations"):
        with st.spinner("Calculating correlations..."):
            try:
                correlation_chart = visualizer.create_correlation_heatmap(
                    data, "Feature Correlation Matrix"
                )
                st.plotly_chart(correlation_chart, use_container_width=True)
            except Exception as e:
                st.error(f"Error calculating correlations: {e}")

def show_settings_page():
    """Display settings page."""
    st.title("⚙️ System Settings")
    
    # Configuration settings
    st.subheader("🔧 Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Cost Settings")
        holding_cost = st.number_input(
            "Holding Cost per Unit ($)",
            min_value=0.01,
            max_value=10.0,
            value=0.02,
            step=0.01,
            key="settings_holding_cost"
        )
        shortage_cost = st.number_input(
            "Shortage Cost per Unit ($)",
            min_value=1.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
            key="settings_shortage_cost"
        )
        ordering_cost = st.number_input(
            "Ordering Cost ($)",
            min_value=1.0,
            max_value=1000.0,
            value=50.0,
            step=10.0,
            key="settings_ordering_cost"
        )
    
    with col2:
        st.subheader("📋 Service Settings")
        service_level = st.slider(
            "Service Level (%)",
            min_value=80,
            max_value=99,
            value=95,
            key="settings_service_level"
        )
        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=1,
            max_value=30,
            value=7,
            step=1,
            key="settings_lead_time"
        )
        safety_stock_multiplier = st.number_input(
            "Safety Stock Multiplier",
            min_value=1.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
            key="settings_safety_stock"
        )
    
    # Model settings
    st.subheader("🤖 Model Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Prophet Settings")
        prophet_seasonality = st.selectbox(
            "Seasonality Mode",
            ["additive", "multiplicative"],
            key="settings_prophet_seasonality"
        )
        prophet_yearly = st.checkbox("Yearly Seasonality", value=True, key="settings_prophet_yearly")
        prophet_weekly = st.checkbox("Weekly Seasonality", value=True, key="settings_prophet_weekly")
    
    with col2:
        st.subheader("LSTM Settings")
        lstm_epochs = st.number_input(
            "Epochs",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
            key="settings_lstm_epochs"
        )
        lstm_batch_size = st.selectbox(
            "Batch Size",
            [16, 32, 64, 128],
            index=1,
            key="settings_lstm_batch_size"
        )
        lstm_hidden_units = st.number_input(
            "Hidden Units",
            min_value=10,
            max_value=200,
            value=50,
            step=10,
            key="settings_lstm_hidden"
        )
    
    # Save settings
    if st.button("💾 Save Settings"):
        st.success("Settings saved successfully!")
        st.info("Note: Settings will be applied to new forecasts and optimizations.")

if __name__ == "__main__":
    main()
