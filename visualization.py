import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

"""
Visualization utilities for sentiment analysis models.

This module provides functions for creating visualizations of model performance,
confusion matrices, and other analysis plots.
"""

def plot_confusion_matrix(cm, title="Confusion Matrix", save_path=None):
    """
    Plot confusion matrix heatmap
    
    Args:
        cm (array): Confusion matrix array
        title (str): Title for the plot
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()


def plot_metrics_comparison(metrics_dict, title="Model Performance Metrics", save_path=None):
    """
    Plot a bar chart comparing different metrics
    
    Args:
        metrics_dict (dict): Dictionary containing metric names and values
        title (str): Title for the plot
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    metrics = list(metrics_dict.keys())
    values = list(metrics_dict.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.title(title)
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison saved to {save_path}")
    else:
        plt.show()


def plot_cv_scores(cv_scores, title="Cross-Validation Scores", save_path=None):
    """
    Plot cross-validation scores across folds
    
    Args:
        cv_scores (array): Cross-validation scores
        title (str): Title for the plot
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    plt.figure(figsize=(10, 6))
    folds = range(1, len(cv_scores) + 1)
    
    plt.plot(folds, cv_scores, 'o-', linewidth=2, markersize=8, color='blue')
    plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', 
                label=f'Mean: {cv_scores.mean():.3f}')
    plt.fill_between(folds, cv_scores.mean() - cv_scores.std(), 
                     cv_scores.mean() + cv_scores.std(), alpha=0.2, color='blue')
    
    plt.title(title)
    plt.xlabel('Fold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"CV scores plot saved to {save_path}")
    else:
        plt.show()


def plot_feature_importance(feature_names, coefficients, top_n=20, title="Feature Importance", save_path=None):
    """
    Plot feature importance for the top N features
    
    Args:
        feature_names (array): Feature names
        coefficients (array): Feature coefficients
        top_n (int): Number of top features to display
        title (str): Title for the plot
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    # Get top positive and negative features
    feature_importance = list(zip(feature_names, coefficients))
    positive_features = sorted(feature_importance, key=lambda x: x[1], reverse=True)[:top_n]
    negative_features = sorted(feature_importance, key=lambda x: x[1])[:top_n]
    
    # Combine and sort for plotting
    all_features = positive_features + negative_features
    all_features.sort(key=lambda x: x[1])
    
    features, coefs = zip(*all_features)
    colors = ['red' if coef < 0 else 'blue' for coef in coefs]
    
    plt.figure(figsize=(12, 8))
    y_pos = np.arange(len(features))
    
    plt.barh(y_pos, coefs, color=colors, alpha=0.7)
    plt.yticks(y_pos, features)
    plt.xlabel('Coefficient Value')
    plt.title(title)
    plt.grid(axis='x', alpha=0.3)
    
    # Add legend
    plt.legend(['Negative (Red)', 'Positive (Blue)'], loc='lower right')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()


def plot_training_curves(train_scores, val_scores, title="Training Curves", save_path=None):
    """
    Plot training and validation curves
    
    Args:
        train_scores (array): Training scores
        val_scores (array): Validation scores
        title (str): Title for the plot
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_scores) + 1)
    
    plt.plot(epochs, train_scores, 'o-', label='Training', color='blue')
    plt.plot(epochs, val_scores, 'o-', label='Validation', color='red')
    
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()


def create_evaluation_dashboard(metrics, cv_results, confusion_matrix, save_path=None):
    """
    Create a comprehensive evaluation dashboard
    
    Args:
        metrics (dict): Dictionary containing evaluation metrics
        cv_results (dict): Cross-validation results
        confusion_matrix (array): Confusion matrix
        save_path (str, optional): Path to save the plot. If None, displays the plot.
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Metrics bar chart (exclude confusion_matrix as it's not a scalar metric)
    scalar_metrics = {k: v for k, v in metrics.items() if k != 'confusion_matrix'}
    metric_names = list(scalar_metrics.keys())
    metric_values = list(scalar_metrics.values())
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'lightpink', 'lightblue', 'lightyellow']
    bars = ax1.bar(metric_names, metric_values, color=colors[:len(metric_names)])
    ax1.set_title('Model Performance Metrics')
    ax1.set_ylabel('Score')
    ax1.set_ylim(0, 1.1)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, value in zip(bars, metric_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    # 2. Confusion Matrix
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'], ax=ax2)
    ax2.set_title('Confusion Matrix')
    ax2.set_ylabel('Actual')
    ax2.set_xlabel('Predicted')
    
    # 3. Cross-validation scores
    cv_scores = cv_results['cv_accuracy_scores']
    folds = range(1, len(cv_scores) + 1)
    ax3.plot(folds, cv_scores, 'o-', linewidth=2, markersize=6, color='blue')
    ax3.axhline(y=cv_scores.mean(), color='red', linestyle='--', 
                label=f'Mean: {cv_scores.mean():.3f}')
    ax3.set_title('Cross-Validation Scores')
    ax3.set_xlabel('Fold')
    ax3.set_ylabel('Accuracy')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Summary statistics
    ax4.axis('off')
    summary_text = f"""
    Model Performance Summary:
    
    Accuracy: {metrics['accuracy']:.3f}
    Precision: {metrics['precision']:.3f}
    Recall: {metrics['recall']:.3f}
    F1-Score: {metrics['f1_score']:.3f}
    
    Cross-Validation:
    Mean Accuracy: {cv_results['cv_accuracy_mean']:.3f} ± {cv_results['cv_accuracy_std']:.3f}
    Mean F1-Score: {cv_results['cv_f1_mean']:.3f} ± {cv_results['cv_f1_std']:.3f}
    """
    ax4.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Evaluation dashboard saved to {save_path}")
    else:
        plt.show()
