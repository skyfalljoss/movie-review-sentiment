# Sentiment Analysis - Modular Structure

This project has been refactored into a clean, modular structure for better maintainability and organization.

## 📁 Project Structure

```
movie-reviews/
├── sentiment_core.py          # Core sentiment analysis functionality
├── evaluation_utils.py        # Model evaluation and testing utilities  
├── visualization.py           # Plotting and visualization tools
├── evaluate.py               # Main evaluation script
├── __init__.py               # Package initialization
├── requirements.txt          # Dependencies
└── README_MODULES.md         # This file
```

## 🔧 Module Overview

### 1. `sentiment_core.py`
**Core sentiment analysis functionality**

- `calcSentiment_train(trainingFile)` - Train model from JSONL file
- `calcSentiment_test(review)` - Predict sentiment for a single review
- `calcSentiment_train_from_data(reviews, sentiments)` - Train from data arrays
- `get_model_components()` - Access trained model components
- `is_model_trained()` - Check if model is ready

**Key Features:**
- Text preprocessing (lowercase, URL removal, HTML stripping)
- NLTK lemmatization and stopword filtering
- Logistic regression with n-gram features
- Class balancing for imbalanced datasets

### 2. `evaluation_utils.py`
**Model evaluation and testing utilities**

- `evaluate_model_holdout(trainingFile)` - Train/test split evaluation
- `cross_validate_model(trainingFile)` - K-fold cross-validation
- `comprehensive_evaluation(trainingFile)` - Full evaluation pipeline
- `test_on_sample_reviews()` - Qualitative testing
- `analyze_feature_importance(top_n)` - Feature analysis

**Key Features:**
- Multiple evaluation metrics (accuracy, precision, recall, F1)
- Cross-validation with configurable folds
- Feature importance analysis
- Sample review testing

### 3. `visualization.py`
**Plotting and visualization tools**

- `plot_confusion_matrix(cm, title, save_path)` - Confusion matrix heatmap
- `plot_metrics_comparison(metrics_dict)` - Metrics bar chart
- `plot_cv_scores(cv_scores)` - Cross-validation scores plot
- `plot_feature_importance(features, coefficients)` - Feature importance plot
- `create_evaluation_dashboard(metrics, cv_results, cm)` - Comprehensive dashboard

**Key Features:**
- High-quality matplotlib/seaborn visualizations
- Optional plot saving to files
- Comprehensive evaluation dashboard
- Customizable styling and formatting

### 4. `evaluate.py`
**Main evaluation script**

- `run_evaluation_with_visualizations(trainingFile, save_plots, output_dir)` - Complete evaluation pipeline

**Key Features:**
- Clean interface to all modules
- Optional plot saving
- Comprehensive evaluation workflow

## 🚀 Usage Examples

### Basic Usage
```python
from sentiment_core import calcSentiment_train, calcSentiment_test

# Train the model
calcSentiment_train("trainingFile.jsonlist")

# Test a review
prediction = calcSentiment_test("This movie was fantastic!")
print("Positive" if prediction else "Negative")
```

### Comprehensive Evaluation
```python
from evaluation_utils import comprehensive_evaluation

# Run full evaluation
metrics, cv_results = comprehensive_evaluation("trainingFile.jsonlist")
```

### With Visualizations
```python
from evaluate import run_evaluation_with_visualizations

# Run evaluation with saved plots
metrics, cv_results = run_evaluation_with_visualizations(
    "trainingFile.jsonlist", 
    save_plots=True, 
    output_dir="results"
)
```

### Individual Components
```python
from evaluation_utils import evaluate_model_holdout, cross_validate_model
from visualization import plot_confusion_matrix, plot_metrics_comparison

# Holdout validation
metrics, y_test, y_pred = evaluate_model_holdout("trainingFile.jsonlist")

# Cross-validation
cv_results = cross_validate_model("trainingFile.jsonlist")

# Visualizations
plot_confusion_matrix(metrics['confusion_matrix'])
plot_metrics_comparison({k: v for k, v in metrics.items() if k != 'confusion_matrix'})
```

## 📦 Package Usage

You can also use the package as a whole:

```python
# Import everything at once
from sentiment_analysis import (
    calcSentiment_train, 
    calcSentiment_test,
    comprehensive_evaluation,
    plot_confusion_matrix
)

# Use the functions
calcSentiment_train("trainingFile.jsonlist")
metrics, cv_results = comprehensive_evaluation("trainingFile.jsonlist")
```

## 🔄 Migration from Original Code

The original `evaluate.py` contained all functionality in one file. Now it's split into:

- **Core logic** → `sentiment_core.py`
- **Evaluation functions** → `evaluation_utils.py`  
- **Plotting functions** → `visualization.py`
- **Main script** → `evaluate.py` 

## ✅ Benefits of Modular Structure

1. **Maintainability**: Each module has a single responsibility
2. **Reusability**: Functions can be imported and used independently
3. **Testability**: Individual modules can be tested separately
4. **Scalability**: Easy to add new features to specific modules
5. **Documentation**: Clear separation makes code easier to understand
6. **Collaboration**: Different team members can work on different modules


This modular structure makes the codebase much more professional and maintainable!
