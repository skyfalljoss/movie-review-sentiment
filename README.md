# Movie Review Sentiment Analysis

A machine learning project that implements sentiment analysis for movie reviews using Logistic Regression with n-gram features. This project can classify movie reviews as positive or negative sentiment.



## Features

- **Advanced Text Preprocessing**: URL removal, HTML tag stripping, punctuation removal, lemmatization
- **N-gram Feature Extraction**: Uses both unigrams and bigrams for better text representation
- **Class Balancing**: Handles imbalanced datasets with automatic weight adjustment
- **NLTK Integration**: Uses WordNet lemmatization and English stopwords
- **Robust Classification**: Binary sentiment classification (positive/negative)

## Files Description

- `sentiment-analysis.py` - Main sentiment analysis implementation
- `evaluate.py` - Evaluate the model
- `practice_test_problems1.py` - Test cases for validation
- `trainingFile.jsonlist` - Training data in JSON Lines format
- `json.txt` - Additional data file
- `requirements.txt` - Python dependencies

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. The NLTK data will be automatically downloaded when you first run the script.

## Usage

### Training the Model

```python
from main import calcSentiment_train, calcSentiment_test

# Train the model using the training data
calcSentiment_train('trainingFile.jsonlist')
```

### Making Predictions

```python
# Classify a movie review
review = "This movie was absolutely fantastic! I loved every minute of it."
sentiment = calcSentiment_test(review)
print(f"Positive sentiment: {sentiment}")  # True for positive, False for negative
```

### Running the Grader

To test/evaluate your implementation against the provided test cases:

```bash
python evaluate.py
```

## Data Format

The training data (`trainingFile.jsonlist`) should be in JSON Lines format where each line contains:

```json
{"review": "Movie review text here...", "sentiment": true}
```

- `review`: The movie review text
- `sentiment`: Boolean value (true for positive, false for negative)

## Implementation Details

### Text Preprocessing Pipeline

1. **Lowercasing**: Convert text to lowercase for case insensitivity
2. **URL Removal**: Remove web links using regex
3. **HTML Tag Stripping**: Remove HTML markup
4. **Punctuation Removal**: Remove all punctuation characters
5. **Numeric Removal**: Remove numbers
6. **Whitespace Normalization**: Clean up extra spaces

### Feature Engineering

- **Tokenization**: Split text into individual words
- **Lemmatization**: Reduce words to their base forms using NLTK's WordNetLemmatizer
- **Stopword Removal**: Filter out common English stopwords
- **N-gram Features**: Extract both single words (unigrams) and word pairs (bigrams)
- **Binary Features**: Use presence/absence rather than word counts

### Model Configuration

- **Algorithm**: Logistic Regression with L2 regularization
- **Class Weighting**: Automatic balancing for imbalanced datasets
- **Vocabulary Size**: Limited to 10,000 most frequent terms
- **Document Frequency**: Terms appearing in <5 documents or >70% of documents are filtered out

## Performance

The implementation is optimized for:
- **Training Time**: < 120 seconds for typical datasets
- **Prediction Time**: < 10 seconds per prediction
- **Memory Efficiency**: Limited vocabulary size and sparse feature representation

## Author

**Phong Nguyen**  



## Dependencies

- Python 3.7+
- scikit-learn >= 1.0.0
- nltk >= 3.7

## License
