"""
Model Module
Functions for training and evaluating linear regression model
"""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import math

def prepare_features_target(df, feature_cols, target_col):
    """
    Prepare features and target variables
    
    Args:
        df: DataFrame with data
        feature_cols: List of column names for features
        target_col: Column name for target
        
    Returns:
        X: Features DataFrame
        y: Target Series
    """
    X = df[feature_cols]
    y = df[target_col]
    return X, y

def split_data(X, y, test_size=0.3, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        X: Features
        y: Target
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def train_linear_regression(X_train, y_train):
    """
    Train a linear regression model
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Trained LinearRegression model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        
    Returns:
        Dictionary with evaluation metrics
    """
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    metrics = {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2_score': r2,
        'predictions': predictions
    }
    
    return metrics

def get_feature_importance(model, feature_names):
    """
    Get feature coefficients (importance)
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        DataFrame with features and their coefficients
    """
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_
    })
    coef_df = coef_df.sort_values('coefficient', key=abs, ascending=False)
    return coef_df

def print_model_summary(model, metrics, X_train):
    """
    Print a formatted model summary
    
    Args:
        model: Trained model
        metrics: Dictionary of evaluation metrics
        X_train: Training features (for getting feature names)
    """
    print("\n" + "=" * 50)
    print("MODEL SUMMARY")
    print("=" * 50)
    
    print(f"\nIntercept: {model.intercept_:.4f}")
    
    print("\nCoefficients:")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"  {feature}: {coef:.4f}")
    
    print("\nEvaluation Metrics:")
    print(f"  R² Score: {metrics['r2_score']:.4f}")
    print(f"  Mean Absolute Error: ${metrics['mae']:.2f}")
    print(f"  Root Mean Squared Error: ${metrics['rmse']:.2f}")
