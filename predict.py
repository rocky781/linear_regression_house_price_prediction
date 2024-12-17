"""
Prediction Script
Make predictions for new customers
"""

import sys
import os

# Add the project directory to the path
sys.path.insert(0, '.')

from model import train_linear_regression, prepare_features_target
import pandas as pd
import pickle

def load_trained_model(model_path):
    """
    Load a trained model from file
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Trained model
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def save_trained_model(model, model_path):
    """
    Save a trained model to file
    
    Args:
        model: Trained model
        model_path: Path to save the model
    """
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

def predict_customer_spending(model, avg_session_length, time_on_app, 
                             time_on_website, length_of_membership):
    """
    Predict yearly spending for a new customer
    
    Args:
        model: Trained linear regression model
        avg_session_length: Average session length
        time_on_app: Time spent on app
        time_on_website: Time spent on website
        length_of_membership: Years of membership
        
    Returns:
        Predicted yearly spending
    """
    features = [[avg_session_length, time_on_app, time_on_website, length_of_membership]]
    prediction = model.predict(features)[0]
    return prediction

def main():
    """
    Example usage of making predictions
    """
    # Example customer data
    test_customers = [
        {
            'avg_session_length': 35,
            'time_on_app': 15,
            'time_on_website': 38,
            'length_of_membership': 4
        },
        {
            'avg_session_length': 32,
            'time_on_app': 11,
            'time_on_website': 37,
            'length_of_membership': 3
        },
        {
            'avg_session_length': 34,
            'time_on_app': 14,
            'time_on_website': 35,
            'length_of_membership': 5
        }
    ]
    
    print("Customer Spending Predictions")
    print("=" * 50)
    
    for i, customer in enumerate(test_customers, 1):
        print(f"\nCustomer {i}:")
        print(f"  Avg Session Length: {customer['avg_session_length']}")
        print(f"  Time on App: {customer['time_on_app']}")
        print(f"  Time on Website: {customer['time_on_website']}")
        print(f"  Length of Membership: {customer['length_of_membership']}")
        
        # Note: In production, load the trained model from file
        # For demo purposes, we just show the expected prediction format
        print(f"  Predicted Spending: (load model to get prediction)")

if __name__ == "__main__":
    main()
