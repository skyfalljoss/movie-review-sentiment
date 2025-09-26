"""
Main evaluation script for sentiment analysis models.

This script provides a clean interface to run comprehensive evaluations
using the modular sentiment analysis components.
"""

from evaluation_utils import (
    evaluate_model_holdout,
    cross_validate_model,
    comprehensive_evaluation,
    test_on_sample_reviews
)
from visualization import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_cv_scores,
    create_evaluation_dashboard
)


def run_evaluation_with_visualizations(trainingFile, save_plots=False, output_dir="plots"):
    """
    Run comprehensive evaluation with optional visualizations
    
    Args:
        trainingFile (str): Path to JSONL training data
        save_plots (bool): Whether to save plots to files
        output_dir (str): Directory to save plots (if save_plots=True)
    """
    import os
    
    if save_plots and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Run comprehensive evaluation
    metrics, cv_results = comprehensive_evaluation(trainingFile)
    
    # Create visualizations
    if save_plots:
        plot_confusion_matrix(
            metrics['confusion_matrix'], 
            "Holdout Validation - Confusion Matrix",
            os.path.join(output_dir, "confusion_matrix.png")
        )
        
        plot_metrics_comparison(
            {k: v for k, v in metrics.items() if k != 'confusion_matrix'},
            "Model Performance Metrics",
            os.path.join(output_dir, "metrics_comparison.png")
        )
        
        plot_cv_scores(
            cv_results['cv_accuracy_scores'],
            "Cross-Validation Scores",
            os.path.join(output_dir, "cv_scores.png")
        )
        
        create_evaluation_dashboard(
            metrics, cv_results, metrics['confusion_matrix'],
            os.path.join(output_dir, "evaluation_dashboard.png")
        )
    else:
        # Display plots
        plot_confusion_matrix(metrics['confusion_matrix'], "Holdout Validation - Confusion Matrix")
        plot_metrics_comparison({k: v for k, v in metrics.items() if k != 'confusion_matrix'})
        plot_cv_scores(cv_results['cv_accuracy_scores'], "Cross-Validation Scores")
    
    return metrics, cv_results

# Example usage:
if __name__ == "__main__":
    # Run comprehensive evaluation with visualizations
    print("Running comprehensive evaluation...")
    metrics, cv_results = run_evaluation_with_visualizations("trainingFile.jsonlist", save_plots=True)
    
    # Test on sample reviews
    test_on_sample_reviews()
    
    print("\nEvaluation complete! Check the 'plots' directory for saved visualizations.")
    