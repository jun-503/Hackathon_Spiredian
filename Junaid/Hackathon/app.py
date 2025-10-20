import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from data_generator import (
    generate_forecast_data,
    generate_regional_data,
    generate_cost_data,
    calculate_metrics
)

# -------- PAGE CONFIG --------
st.set_page_config(layout="wide", page_title="AuraTech Electronics", page_icon="📦")

# -------- CUSTOM STYLING --------
st.markdown("""
    <style>
        /* Background */
        .stApp {
            background: linear-gradient(to bottom right, #f9fafb, #f3f4f6);
        }

        /* Header */
        .main-header {
            background: linear-gradient(90deg, #1e40af, #2563eb, #4f46e5);
            padding: 2rem 2rem;
            border-radius: 0 0 16px 16px;
            color: white;
            box-shadow: 0 10px 25px rgba(0,0,0,0.15);
            margin-bottom: 2rem;
        }
        .main-header h1 {
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0;
        }
        .main-header p {
            font-size: 1.1rem;
            margin: 0.5rem 0 0 0;
            color: #bfdbfe;
        }

        /* Card styling */
        .filter-section, .chart-section {
            background: white;
            padding: 2rem;
            border-radius: 16px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
            border: 1px solid #f1f5f9;
            margin-bottom: 2rem;
        }

        .chart-header {
            color: #1e293b;
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }

        .chart-subtitle {
            color: #64748b;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }

        /* Footer */
        .footer {
            background: linear-gradient(90deg, #1e40af, #2563eb, #4f46e5);
            color: white;
            text-align: center;
            padding: 2rem 0;
            border-radius: 16px 16px 0 0;
            margin-top: 3rem;
        }

        .footer p {
            margin: 0.25rem 0;
            font-size: 1.05rem;
        }

        #MainMenu, footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)


def style_axes(fig, x_label=None, y_label=None):
    fig.update_xaxes(
        title_text=x_label,
        title_font=dict(color='black', size=14, family='Arial Black'),
        tickfont=dict(color='black', size=12),
        showgrid=True, gridcolor='#f1f5f9'
    )
    fig.update_yaxes(
        title_text=y_label,
        title_font=dict(color='black', size=14, family='Arial Black'),
        tickfont=dict(color='black', size=12),
        showgrid=True, gridcolor='#f1f5f9'
    )
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    return fig



# -------- HEADER --------
st.markdown("""
<div class="main-header">
    <h1>📦 AuraTech Electronics</h1>
    <p>Smart Inventory Optimization System</p>
</div>
""", unsafe_allow_html=True)


st.markdown("""
<style>
    /* Remove white blocks and tighten spacing for all sections */
    .chart-section {
        background: none !important;
        box-shadow: none !important;
        border: none !important;
        margin-top: 1.5rem !important;
        padding: 0 !important;
    }

    /* Consistent heading style */
    .section-header {
        color: #1e3a8a;
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        margin-top: 2rem;
    }

    .section-subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 1.25rem;
    }

    /* Darker X/Y labels for all charts */
    .js-plotly-plot .xtitle,
    .js-plotly-plot .ytitle {
        fill: #1e293b !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


# -------- FILTER & ANALYSIS SECTION --------
st.markdown(f"""
<div class="chart-section" style="margin-top:1.5rem;">
    <h2 style="color:#1e3a8a; font-size:1.4rem; font-weight:800; margin-bottom:0.5rem;">
        Filter & Analyze
    </h2>
    <p style="color:#64748b; font-size:1rem; margin-bottom:1.25rem;">
        Use the filters below to analyze inventory metrics and forecast trends by region and component.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    region = st.selectbox("Select Region", ["Karachi", "Lahore", "Islamabad", "Peshawar"], index=0)
with col2:
    component = st.selectbox("Select Component", ["Component X", "Component Y", "Component Z"], index=0)




# -------- DATA SETUP --------
forecast_df, accuracy = generate_forecast_data(region, component)
regional_df = generate_regional_data(component)
cost_df = generate_cost_data(region, component)
metrics = calculate_metrics(region, component, accuracy)

# -------- 90-DAY FORECAST --------
st.markdown("""
<div class="chart-section">
    <h2 style="color:#1e3a8a; font-size:1.4rem; font-weight:800; margin-bottom:0.5rem;">
        90-Day Demand Forecast
    </h2>
    <p style="color:#64748b; font-size:1rem; margin-bottom:1.25rem;">
        {component} - {region} Region
    </p>
</div>
""".format(component=component, region=region), unsafe_allow_html=True)

fig_forecast = go.Figure()

fig_forecast.add_trace(go.Scatter(
    x=forecast_df['Day'], y=forecast_df['Upper_Bound'], mode='lines',
    line=dict(width=0), showlegend=False
))
fig_forecast.add_trace(go.Scatter(
    x=forecast_df['Day'], y=forecast_df['Lower_Bound'], fill='tonexty',
    mode='lines', line=dict(width=0), fillcolor='rgba(59, 130, 246, 0.2)', name='95% Confidence Interval'
))
fig_forecast.add_trace(go.Scatter(
    x=forecast_df['Day'], y=forecast_df['Actual'],
    mode='lines+markers', name='Actual Demand',
    line=dict(color='#10b981', width=3)
))
fig_forecast.add_trace(go.Scatter(
    x=forecast_df['Day'], y=forecast_df['Predicted'],
    mode='lines+markers', name='Predicted Demand',
    line=dict(color='#3b82f6', width=3, dash='dash')
))

fig_forecast.update_layout(
    height=450, plot_bgcolor='white', paper_bgcolor='white',
    hovermode='x unified', margin=dict(l=40, r=40, t=20, b=40),
    legend=dict(orientation='h', x=0.5, xanchor='center', y=1.1)
)

fig_forecast.update_xaxes(title_font=dict(color='black', size=14), tickfont=dict(color='black', size=12))
fig_forecast.update_yaxes(title_font=dict(color='black', size=14), tickfont=dict(color='black', size=12))
fig_forecast = style_axes(fig_forecast, x_label="Day", y_label="Demand (Units)")


st.plotly_chart(fig_forecast, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ================== REGIONAL PERFORMANCE ==================
st.markdown(f"""
<div class="chart-section">
    <h2 style="color:#1e3a8a; font-size:1.4rem; font-weight:800; margin-bottom:0.5rem;">
        Regional Performance
    </h2>
    <p style="color:#64748b; font-size:1rem; margin-bottom:1.25rem;">
        {component} - All Regions
    </p>
</div>
""", unsafe_allow_html=True)

try:
    region_col = regional_df.columns[0]
    accuracy_col = regional_df.columns[1]
    regional_df[accuracy_col] = regional_df[accuracy_col].astype(str).str.replace('%', '').astype(float)

    colors = [
        '#3b82f6' if r == region else
        '#10b981' if a >= 85 else
        '#f59e0b' if a >= 70 else
        '#ef4444'
        for r, a in zip(regional_df[region_col], regional_df[accuracy_col])
    ]

    fig_regional = go.Figure(data=[go.Bar(
        x=regional_df[region_col],
        y=regional_df[accuracy_col],
        marker=dict(color=colors),
        text=[f"{val:.0f}%" for val in regional_df[accuracy_col]],
        textposition='outside'
    )])

    # ---- Axis + Background Styling ----
    fig_regional.update_xaxes(
        title_text="Region",
        title_font=dict(color='black', size=14, family='Arial Black'),
        tickfont=dict(color='black', size=12)
    )
    fig_regional.update_yaxes(
        title_text="Accuracy (%)",
        title_font=dict(color='black', size=14, family='Arial Black'),
        tickfont=dict(color='black', size=12)
    )
    fig_regional.update_layout(
        height=350,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=40, r=40, t=40, b=40),
        yaxis=dict(range=[0, max(regional_df[accuracy_col]) * 1.15]),
        showlegend=False
    )

    st.plotly_chart(fig_regional, use_container_width=True)

except Exception as e:
    st.error(f"Error displaying regional performance: {str(e)}")

# ================== COST BREAKDOWN ==================
st.markdown(f"""
<div class="chart-section" style="text-align:left; margin-top:2rem;">
    <h2 style="color:#1e3a8a; font-size:1.4rem; font-weight:800; margin-bottom:0.3rem;">
        Cost Breakdown
    </h2>
    <p style="color:#64748b; font-size:1rem; margin-bottom:1rem;">
        {region} - {component}
    </p>
</div>
""", unsafe_allow_html=True)

cost_type_col, cost_amount_col = cost_df.columns[:2]

fig_pie = go.Figure(data=[go.Pie(
    labels=cost_df[cost_type_col],
    values=cost_df[cost_amount_col],
    hole=0.5,
    marker=dict(colors=['#3b82f6', '#ef4444', '#8b5cf6', '#6b7280']),
    textinfo='percent',
    hovertemplate='%{label}<br>$%{value:,}<br>%{percent}'
)])

fig_pie.update_layout(
    height=380,
    margin=dict(t=40, b=100, l=40, r=40),
    plot_bgcolor='white',
    paper_bgcolor='white',
    font=dict(color='black', size=14, family='Arial'),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.25,        # pushes legend below the chart
        xanchor="center",
        x=0.5,
        font=dict(color="black", size=13)
    )
)

st.plotly_chart(fig_pie, use_container_width=True)



st.markdown("""
<div class="footer-separator">
    <p style='margin: 0;'>End of Analysis</p>
</div>

<div class="footer">
    <p style='margin: 0;'><strong>AuraTech Electronics</strong></p>
    <p style='margin: 0;'>Powered by Team UET</p>
</div>
""", unsafe_allow_html=True)