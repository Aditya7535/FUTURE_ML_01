import pandas as pd
import os

def main():
    print("Loading raw training data (train.csv)...")
    train_path = 'train.csv'
    if not os.path.exists(train_path):
        print(f"Error: {train_path} not found. Please extract the Kaggle dataset in this folder.")
        return
        
    df = pd.read_csv(train_path, usecols=['date', 'sales'])
    
    print("Aggregating daily sales to reduce file size...")
    df['date'] = pd.to_datetime(df['date'])
    daily_sales = df.groupby('date')['sales'].sum().reset_index()
    
    out_path = 'daily_sales_aggregated.csv'
    daily_sales.to_csv(out_path, index=False)
    print(f"Success! Saved aggregated data to {out_path}")
    print("The data is now optimized for the web app.")

if __name__ == '__main__':
    main()
