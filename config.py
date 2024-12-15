"""
Configuration Module
Project configuration and constants
"""

# Project paths
PROJECT_ROOT = "."
DATA_PATH = "Ecommerce Customers"
OUTPUT_DIR = "output"

# Feature columns for the model
FEATURE_COLUMNS = [
    'Avg. Session Length',
    'Time on App',
    'Time on Website',
    'Length of Membership'
]

# Target column
TARGET_COLUMN = 'Yearly Amount Spent'

# Model configuration
TEST_SIZE = 0.3
RANDOM_STATE = 42

# Visualization settings
PLOT_STYLE = "whitegrid"
FIGURE_SIZE = (10, 6)

# Model evaluation thresholds
ACCEPTABLE_R2_SCORE = 0.8
ACCEPTABLE_RMSE = 50.0
