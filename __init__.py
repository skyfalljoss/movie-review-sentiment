"""
Sentiment Analysis Package

A modular sentiment analysis system using Logistic Regression with n-gram features.
This package provides tools for training, evaluating, and visualizing sentiment analysis models.

Modules:
- sentiment_core: Core sentiment analysis functionality
- evaluation_utils: Model evaluation and testing utilities
- visualization: Plotting and visualization tools
- evaluate: Main evaluation script with comprehensive analysis

Usage:
    from sentiment_core import calcSentiment_train, calcSentiment_test
    from evaluation_utils import comprehensive_evaluation
    from visualization import plot_confusion_matrix
"""

__version__ = "1.0.0"
__author__ = "Phong Nguyen"

# Import main functions for easy access
from sentiment_core import (
    calcSentiment_train,
    calcSentiment_test,
    calcSentiment_train_from_data,
    get_model_components,
    is_model_trained
)

from evaluation_utils import (
    evaluate_model_holdout,
    cross_validate_model,
    comprehensive_evaluation,
    test_on_sample_reviews,
    analyze_feature_importance
)

from visualization import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_cv_scores,
    plot_feature_importance,
    create_evaluation_dashboard
)

__all__ = [
    # Core functionality
    'calcSentiment_train',
    'calcSentiment_test', 
    'calcSentiment_train_from_data',
    'get_model_components',
    'is_model_trained',
    
    # Evaluation utilities
    'evaluate_model_holdout',
    'cross_validate_model',
    'comprehensive_evaluation',
    'test_on_sample_reviews',
    'analyze_feature_importance',
    
    # Visualization
    'plot_confusion_matrix',
    'plot_metrics_comparison',
    'plot_cv_scores',
    'plot_feature_importance',
    'create_evaluation_dashboard'
]
