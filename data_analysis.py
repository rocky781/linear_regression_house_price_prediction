"""
Data Analysis Module
Functions for loading and analyzing customer data
"""

import pandas as pd
import os

def load_customer_data(data_path):
    """
    Load the customer dataset from CSV file
    
    Args:
        data_path: Path to the Ecommerce Customers CSV file
        
    Returns:
        DataFrame containing customer data
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")
    
    customers = pd.read_csv(data_path)
    return customers

def get_data_summary(df):
    """
    Get summary statistics of the customer data
    
    Args:
        df: Customer DataFrame
        
    Returns:
        Dictionary with data summary
    """
    summary = {
        'num_rows': len(df),
        'num_columns': len(df.columns),
        'columns': df.columns.tolist(),
        'numerical_columns': df.select_dtypes(include=['float64', 'int64']).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
        'missing_values': df.isnull().sum().to_dict(),
        'statistics': df.describe()
    }
    return summary

def get_column_info(df):
    """
    Get information about each column
    
    Args:
        df: Customer DataFrame
        
    Returns:
        DataFrame with column information
    """
    info_data = []
    for col in df.columns:
        info_data.append({
            'column': col,
            'dtype': str(df[col].dtype),
            'non_null': df[col].count(),
            'null_count': df[col].isnull().sum(),
            'unique_values': df[col].nunique()
        })
    return pd.DataFrame(info_data)
