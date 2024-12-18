"""
Test Module
Tests for the linear regression project functions
"""

import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, '.')

from data_analysis import get_data_summary, get_column_info
from model import prepare_features_target, train_linear_regression, evaluate_model

class TestDataAnalysis(unittest.TestCase):
    """Tests for data analysis functions"""
    
    def setUp(self):
        """Set up test data"""
        self.test_data = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [5, 4, 3, 2, 1],
            'target': [10, 20, 30, 40, 50]
        })
    
    def test_get_data_summary(self):
        """Test data summary generation"""
        summary = get_data_summary(self.test_data)
        self.assertEqual(summary['num_rows'], 5)
        self.assertEqual(summary['num_columns'], 3)
    
    def test_get_column_info(self):
        """Test column info generation"""
        info = get_column_info(self.test_data)
        self.assertEqual(len(info), 3)

class TestModel(unittest.TestCase):
    """Tests for model functions"""
    
    def setUp(self):
        """Set up test data"""
        np.random.seed(42)
        self.X = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100),
            'feature3': np.random.rand(100)
        })
        self.y = pd.Series(np.random.rand(100) * 100)
    
    def test_prepare_features_target(self):
        """Test feature/target preparation"""
        X, y = prepare_features_target(
            pd.concat([self.X, self.y], axis=1),
            ['feature1', 'feature2', 'feature3'],
            'target'
        )
        self.assertEqual(len(X), 100)
        self.assertEqual(len(y), 100)
    
    def test_train_model(self):
        """Test model training"""
        model = train_linear_regression(self.X[:80], self.y[:80])
        self.assertIsNotNone(model.coef_)
        self.assertIsNotNone(model.intercept_)

if __name__ == '__main__':
    unittest.main()
