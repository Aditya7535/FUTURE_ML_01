App: https://futureml01-kn49ws8y6tpw9xwbwy3vbw.streamlit.app/


Sales Forecasting Model & Web App
A simple ML project that forecasts total daily sales using the Kaggle "Store Sales – Time Series Forecasting" dataset. It includes a command-line script for quick reports and an interactive Streamlit dashboard for stakeholders.
What it does

Aggregates store-level sales data into a daily total sales view
Trains a Random Forest Regressor using date-based features (day, month, year, weekday) to capture seasonality
Generates future sales forecasts with evaluation metrics (MAE, RMSE)
Displays results as interactive charts (Streamlit + Plotly) or a static chart (Matplotlib)

Setup
bashpip install -r requirements.txt
python prepare_data.py      # run once to create daily_sales.csv
streamlit run app.py        # launch the dashboard
Files

prepare_data.py – aggregates raw data into daily totals
forecast_model.py – trains the model and outputs a static chart
app.py – interactive Streamlit dashboard
requirements.txt – dependencies

Skills demonstrated: time-series feature engineering, regression-based forecasting, model evaluation, and business-ready data visualization.
