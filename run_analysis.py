"""
Run script to execute the complete linear regression analysis
"""

import sys
sys.path.insert(0, '.')

from data_analysis import load_customer_data, get_data_summary
from model import prepare_features_target, split_data, train_linear_regression, evaluate_model
from config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN
from utils import print_section, format_currency

def main():
    print_section("Step 1: Load Data")
    customers = load_customer_data(DATA_PATH)
    print(f"Loaded {len(customers)} customer records")
    
    print_section("Step 2: Data Summary")
    summary = get_data_summary(customers)
    print(f"Features: {summary['numerical_columns']}")
    
    print_section("Step 3: Prepare Features")
    X, y = prepare_features_target(customers, FEATURE_COLUMNS, TARGET_COLUMN)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    print_section("Step 4: Split Data")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    print_section("Step 5: Train Model")
    model = train_linear_regression(X_train, y_train)
    print("Model trained successfully!")
    
    print_section("Step 6: Evaluate Model")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"R² Score: {metrics['r2_score']:.4f}")
    print(f"MAE: {format_currency(metrics['mae'])}")
    print(f"RMSE: {format_currency(metrics['rmse'])}")
    
    print_section("Complete!")
    print("Analysis finished successfully!")

if __name__ == "__main__":
    main()
