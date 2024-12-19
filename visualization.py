"""
Visualization Module
Functions for creating EDA visualizations
"""

import matplotlib.pyplot as plt
import seaborn as sns
import os

def setup_plot_style():
    """Set up the visual style for plots"""
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12

def plot_relationship(data, x_col, y_col, output_path=None):
    """
    Create a jointplot showing relationship between two variables
    
    Args:
        data: DataFrame with the data
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        output_path: Path to save the plot (optional)
    """
    plot = sns.jointplot(x=x_col, y=y_col, data=data, alpha=0.5)
    plot.fig.suptitle(f"{x_col} vs {y_col}")
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
    
    return plot

def create_pairplot(data, output_path=None):
    """
    Create a pairplot for all numerical variables
    
    Args:
        data: DataFrame with the data
        output_path: Path to save the plot (optional)
    """
    plot = sns.pairplot(data, kind='scatter', plot_kws={'alpha':0.4}, 
                       diag_kws={'alpha':0.55, 'bins':40})
    plot.fig.suptitle("Pairplot of All Variables", y=1.02)
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
    
    return plot

def plot_with_regression(data, x_col, y_col, output_path=None):
    """
    Create a scatter plot with regression line
    
    Args:
        data: DataFrame with the data
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        output_path: Path to save the plot (optional)
    """
    plot = sns.lmplot(x=x_col, y=y_col, data=data, scatter_kws={'alpha':0.3})
    plot.fig.suptitle(f"{x_col} vs {y_col}")
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
    
    return plot

def plot_predictions(y_actual, y_predicted, output_path=None):
    """
    Plot actual vs predicted values
    
    Args:
        y_actual: Actual target values
        y_predicted: Predicted values
        output_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_actual, y=y_predicted)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted Values")
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

def plot_residuals(residuals, output_path=None):
    """
    Plot distribution of residuals
    
    Args:
        residuals: Array of residual values
        output_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, bins=30, kde=True)
    plt.xlabel("Residuals")
    plt.title("Distribution of Residuals")
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
