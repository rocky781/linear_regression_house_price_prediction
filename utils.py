"""
Utility Functions
Helper functions for the project
"""

import os
import json
from datetime import datetime

def ensure_directory(path):
    """
    Ensure a directory exists, create if it doesn't
    
    Args:
        path: Directory path
    """
    if not os.path.exists(path):
        os.makedirs(path)

def save_results(results, output_path):
    """
    Save results to JSON file
    
    Args:
        results: Dictionary of results
        output_path: Path to save JSON file
    """
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

def load_results(input_path):
    """
    Load results from JSON file
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        Dictionary of results
    """
    with open(input_path, 'r') as f:
        results = json.load(f)
    return results

def get_timestamp():
    """
    Get current timestamp string
    
    Returns:
        Formatted timestamp string
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def print_section(title):
    """
    Print a formatted section header
    
    Args:
        title: Section title
    """
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def format_currency(amount):
    """
    Format amount as currency
    
    Args:
        amount: Numeric amount
        
    Returns:
        Formatted currency string
    """
    return f"${amount:,.2f}"

def validate_data(df, required_columns):
    """
    Validate that dataframe has required columns
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Returns:
        Boolean indicating if validation passed
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Warning: Missing columns: {missing_columns}")
        return False
    return True
