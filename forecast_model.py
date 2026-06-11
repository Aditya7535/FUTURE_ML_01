import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os
import warnings
warnings.filterwarnings('ignore')

# Set plotting style for business-friendly visuals
sns.set_theme(style="whitegrid")

def create_time_features(df):
    """
    Create time-series features based on the datetime index.
    These features help the model understand seasonality and patterns.
    """
    df = df.copy()
    df['dayofweek'] = df.index.dayofweek
    df['quarter'] = df.index.quarter
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['dayofyear'] = df.index.dayofyear
    df['dayofmonth'] = df.index.day
    df['is_weekend'] = df.index.dayofweek.isin([5, 6]).astype(int)
    return df

def main():
    print("Loading historical data...")
    train_path = 'train.csv'
    
    if not os.path.exists(train_path):
        print(f"Error: '{train_path}' not found in the current directory.")
        print("Please ensure the Kaggle dataset is extracted here.")
        return
        
    # Load only necessary columns to save memory
    df = pd.read_csv(train_path, usecols=['date', 'sales'])
    
    print("Aggregating data by day (Total Company Sales)...")
    df['date'] = pd.to_datetime(df['date'])
    # Aggregate sales across all stores and product families
    daily_sales = df.groupby('date')['sales'].sum().reset_index()
    daily_sales.set_index('date', inplace=True)
    
    print("Engineering time-based features...")
    df_features = create_time_features(daily_sales)
    
    # Target variable and features
    y = df_features['sales']
    X = df_features.drop('sales', axis=1)
    
    # Use the last 90 days as a validation set
    test_days = 90
    split_date = daily_sales.index[-test_days]
    
    X_train = X[X.index < split_date]
    y_train = y[y.index < split_date]
    X_test = X[X.index >= split_date]
    y_test = y[y.index >= split_date]
    
    print("Training Random Forest Forecasting Model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print("Evaluating model performance...")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    # Avoid division by zero in MAPE
    non_zero_idx = y_test != 0
    mape = np.mean(np.abs((y_test[non_zero_idx] - predictions[non_zero_idx]) / y_test[non_zero_idx])) * 100
    
    print("\n" + "="*40)
    print(" MODEL EVALUATION (Last 90 Days)")
    print("="*40)
    print(f"Mean Absolute Error (MAE):       {mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE):  {rmse:,.2f}")
    print(f"Mean Absolute Pct Error (MAPE):  {mape:.2f}%")
    print("="*40 + "\n")
    
    print("Generating forecast for the next 30 days...")
    last_date = daily_sales.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)
    future_df = pd.DataFrame(index=future_dates)
    future_df = create_time_features(future_df)
    
    # Retrain on full data for best future forecast
    model_full = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model_full.fit(X, y)
    future_predictions = model_full.predict(future_df)
    future_df['forecast'] = future_predictions
    
    print("Creating business-friendly visualization...")
    plt.figure(figsize=(16, 8))
    
    # Plot last 1 year of historical data for clear context
    plot_start_date = daily_sales.index[-365]
    historical_plot_data = daily_sales[daily_sales.index >= plot_start_date]
    
    # Historical Data Plot
    plt.plot(historical_plot_data.index, historical_plot_data['sales'], 
             label='Historical Sales', color='#2E86AB', linewidth=2.5)
    
    # Forecast Data Plot
    plt.plot(future_df.index, future_df['forecast'], 
             label='30-Day Forecast', color='#F24236', linewidth=2.5, linestyle='--')
    
    # Highlight forecast area
    plt.axvspan(last_date, future_df.index[-1], color='#F24236', alpha=0.1)
    
    # Aesthetics
    plt.title('Daily Total Sales Forecast (Next 30 Days)', fontsize=20, fontweight='bold', pad=20, color='#333333')
    plt.xlabel('Date', fontsize=14, fontweight='bold', color='#555555')
    plt.ylabel('Total Sales Volume', fontsize=14, fontweight='bold', color='#555555')
    plt.legend(fontsize=12, loc='upper left', frameon=True, shadow=True)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Add a marker at the split point
    plt.axvline(x=last_date, color='grey', linestyle=':', alpha=0.8)
    plt.text(last_date, plt.ylim()[1]*0.95, ' Forecast Starts \u2192', color='grey', fontweight='bold', fontsize=12)
    
    # Remove top and right spines
    sns.despine()
    
    plt.tight_layout()
    
    output_img = 'forecast_results.png'
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"\u2713 Visual forecast successfully saved as: {output_img}")
    
    print("\n" + "="*40)
    print(" BUSINESS INSIGHTS")
    print("="*40)
    print(f"1. Total Expected Volume: The projected total sales for the next 30 days is {future_predictions.sum():,.0f} units.")
    print(f"2. Daily Average: We expect an average of {future_predictions.mean():,.0f} units sold per day in the coming month.")
    print(f"3. Model Reliability: Based on historical testing, the model's predictions typically deviate by about {mape:.2f}% from actual results.")
    print("4. Next Steps: Use this expected baseline to adjust inventory or staffing appropriately.")
    print("="*40 + "\n")

if __name__ == '__main__':
    main()
