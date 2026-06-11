import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
import os

# ----------------------------------------------------
# PAGE CONFIGURATION (Must be the first Streamlit command)
# ----------------------------------------------------
st.set_page_config(page_title="Sales Forecaster", page_icon="📈", layout="wide")

# ----------------------------------------------------
# CUSTOM CSS FOR PREMIUM AESTHETICS
# ----------------------------------------------------
st.markdown("""
<style>
    /* Main container padding */
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    
    /* Sleek dark mode metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1e2024, #232529);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 5px 5px 15px rgba(0,0,0,0.1), -5px -5px 15px rgba(255,255,255,0.02);
        color: white;
        transition: transform 0.3s ease;
        border: 1px solid #333;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        border: 1px solid #00d2d3;
    }
    
    .metric-title {
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #a0a5b1;
        font-weight: 600;
        margin-bottom: 10px;
    }
    
    .metric-value {
        font-size: 36px;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #00d2d3, #0984e3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    .metric-subtitle {
        font-size: 12px;
        color: #718096;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# HEADER SECTION
# ----------------------------------------------------
st.title("📈 Enterprise Demand Forecasting")
st.markdown("<p style='font-size: 18px; color: #a0a5b1;'>Interactive Machine Learning dashboard predicting future sales volume based on historical trends.</p>", unsafe_allow_html=True)
st.markdown("---")

# ----------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------
@st.cache_data
def load_default_data():
    if not os.path.exists('daily_sales_aggregated.csv'):
        st.error("Default data not found! Please run `python prepare_data.py` first.")
        st.stop()
    df = pd.read_csv('daily_sales_aggregated.csv')
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    return df

def create_time_features(df):
    df = df.copy()
    df['dayofweek'] = df.index.dayofweek
    df['quarter'] = df.index.quarter
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['dayofyear'] = df.index.dayofyear
    df['dayofmonth'] = df.index.day
    df['is_weekend'] = df.index.dayofweek.isin([5, 6]).astype(int)
    return df

# ----------------------------------------------------
# SIDEBAR: DATA SOURCE & FILE UPLOAD
# ----------------------------------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3256/3256083.png", width=100)
st.sidebar.markdown("## 📂 Data Source")

data_source = st.sidebar.radio("Choose your dataset:", ["Default Kaggle Data", "Upload Custom CSV"])
daily_sales = None

if data_source == "Default Kaggle Data":
    with st.spinner("Loading default Kaggle data..."):
        daily_sales = load_default_data()
else:
    uploaded_file = st.sidebar.file_uploader("Upload your time-series CSV", type=['csv'])
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            
            st.sidebar.markdown("### ⚙️ Column Mapping")
            st.sidebar.info("Tell the model which columns to use for forecasting.")
            
            # Let the user select which columns to use
            date_col = st.sidebar.selectbox("Select the Date column:", raw_df.columns, index=0)
            target_col = st.sidebar.selectbox("Select the Target (Sales/Demand) column:", raw_df.columns, index=min(1, len(raw_df.columns)-1))
            
            # Process the custom data
            df = raw_df[[date_col, target_col]].copy()
            df.rename(columns={date_col: 'date', target_col: 'sales'}, inplace=True)
            
            try:
                # Attempt to parse dates
                df['date'] = pd.to_datetime(df['date'])
                
                # Ensure sales is numeric
                df['sales'] = pd.to_numeric(df['sales'], errors='coerce').fillna(0)
                
                # Aggregate by date in case the user uploads transactional data (multiple rows per day)
                df = df.groupby('date')['sales'].sum().reset_index()
                df.set_index('date', inplace=True)
                
                if len(df) < 14:
                    st.sidebar.error("⚠️ Not enough data! Please upload a dataset spanning at least 14 days.")
                else:
                    daily_sales = df
                    st.sidebar.success("Custom data loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Could not parse the Date column. Error: {e}")
                
        except Exception as e:
            st.sidebar.error(f"Error reading CSV file: {e}")

# Halt execution if no data is available
if daily_sales is None:
    st.info("👈 Please upload a CSV dataset in the sidebar to generate a forecast.")
    st.stop()


# ----------------------------------------------------
# SIDEBAR: FORECAST HORIZON
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("## 🔮 Forecast Settings")
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30, step=1)
st.sidebar.markdown("---")
st.sidebar.info(
    "**How it works**:\n\n"
    "This web app uses a **Random Forest Regressor** to analyze historical data. "
    "It extracts seasonal patterns (like weekends vs weekdays, and monthly trends) to predict future demand."
)

# ----------------------------------------------------
# ML MODELING (ON-THE-FLY)
# ----------------------------------------------------
with st.spinner("Training Machine Learning Model on your data..."):
    df_features = create_time_features(daily_sales)
    y = df_features['sales']
    X = df_features.drop('sales', axis=1)
    
    # Validation step to get MAPE (dynamically size the test set based on data size)
    test_days = min(90, len(daily_sales) // 4) # Use 90 days or 25% of data, whichever is smaller
    if test_days < 7:
        test_days = 7 # Minimum 7 days test
        
    split_date = daily_sales.index[-test_days]
    X_train = X[X.index < split_date]
    y_train = y[y.index < split_date]
    X_test = X[X.index >= split_date]
    y_test = y[y.index >= split_date]
    
    # Train test split model
    model_eval = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_eval.fit(X_train, y_train)
    preds = model_eval.predict(X_test)
    non_zero_idx = y_test != 0
    mape = np.mean(np.abs((y_test[non_zero_idx] - preds[non_zero_idx]) / y_test[non_zero_idx])) * 100
    
    # Full Model for actual forecasting
    model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    # Generate Future DataFrame
    last_date = daily_sales.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days)
    future_df = pd.DataFrame(index=future_dates)
    future_df = create_time_features(future_df)
    
    # Make Predictions
    future_predictions = model.predict(future_df)
    future_df['forecast'] = future_predictions

# ----------------------------------------------------
# BUSINESS INSIGHTS (METRIC CARDS)
# ----------------------------------------------------
st.markdown("### 📊 High-Level Business Insights")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Total Expected Volume</div>
        <div class="metric-value">{future_predictions.sum():,.0f}</div>
        <div class="metric-subtitle">Sum over the next {forecast_days} days</div>
    </div>
    """, unsafe_allow_html=True)
    
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Daily Average Target</div>
        <div class="metric-value">{future_predictions.mean():,.0f}</div>
        <div class="metric-subtitle">Volume expected per day</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Model Accuracy (MAPE)</div>
        <div class="metric-value">{mape:.2f}%</div>
        <div class="metric-subtitle">Historical error margin on last {test_days} days</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ----------------------------------------------------
# INTERACTIVE PLOTLY CHART
# ----------------------------------------------------
st.markdown("### 📈 Interactive Forecast Chart")

# We plot the last year of historical data so the chart isn't overly crowded (or all data if less than a year)
plot_start_date = daily_sales.index[-min(365, len(daily_sales))]
hist_plot = daily_sales[daily_sales.index >= plot_start_date]

fig = go.Figure()

# Historical Line
fig.add_trace(go.Scatter(
    x=hist_plot.index, 
    y=hist_plot['sales'], 
    mode='lines', 
    name='Historical Data',
    line=dict(color='#0984e3', width=2),
    hovertemplate="<b>Date</b>: %{x}<br><b>Actual Volume</b>: %{y:,.0f}<extra></extra>"
))

# Forecast Line
fig.add_trace(go.Scatter(
    x=future_df.index, 
    y=future_df['forecast'], 
    mode='lines', 
    name='Forecasted Future',
    line=dict(color='#00d2d3', width=3, dash='dash'),
    hovertemplate="<b>Date</b>: %{x}<br><b>Forecast</b>: %{y:,.0f}<extra></extra>"
))

# Shaded background for the forecast zone
fig.add_vrect(
    x0=last_date, 
    x1=future_df.index[-1], 
    fillcolor="#00d2d3", 
    opacity=0.05, 
    layer="below", 
    line_width=0,
    annotation_text="Forecast Horizon", 
    annotation_position="top left",
    annotation_font_color="#00d2d3"
)

# Chart Aesthetics
fig.update_layout(
    xaxis_title="",
    yaxis_title="Volume",
    hovermode="x unified",
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(
        orientation="h", 
        yanchor="bottom", 
        y=1.02, 
        xanchor="right", 
        x=1,
        font=dict(color="white")
    ),
    margin=dict(l=0, r=0, t=30, b=0)
)

fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#333')
fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#333')

# Render the chart in Streamlit
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------
# RAW DATA EXPANDER
# ----------------------------------------------------
with st.expander("View Raw Forecast Data"):
    display_df = future_df[['forecast']].copy()
    display_df.index.name = 'Date'
    display_df.rename(columns={'forecast': 'Predicted Volume'}, inplace=True)
    st.dataframe(display_df.style.format("{:,.0f}"))
