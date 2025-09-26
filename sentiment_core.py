"""
Core sentiment analysis functionality.

This module contains the main sentiment analysis implementation using Logistic Regression
with n-gram features. It provides functions to train a sentiment model from labeled JSON data
and classify new text as positive (True) or negative (False).
"""

import json
import re
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

# Download required NLTK resources
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('stopwords', quiet=True)

# Global variables to store the trained model components
_vectorizer = None  # Text vectorization transformer
_classifier = None  # Trained logistic regression model


def _preprocess_text(text):
    """
    Performs multiple cleaning steps:
    - Lowercasing for case insensitivity
    - URL removal to eliminate web links
    - HTML tag stripping for markup cleanup
    - Punctuation removal to reduce noise
    - Numeric character removal for simplicity
    - Whitespace normalization for consistency
    
    Args:
        text (str): Input text
        
    Returns:
        str: Preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def _tokenize_and_lemmatize(text):
    """
    Token processing with lemmatization.
    
    Converts preprocessed text into normalized word tokens.
    
    Args:
        text (str): Preprocessed text from _preprocess_text
        
    Returns:
        list: Lemmatized tokens (words in base form)
    """
    # Preprocess the text first
    text = _preprocess_text(text)
    
    # Get stopwords
    stop_words = set(stopwords.words('english'))
    
    # Initialize lemmatizer
    lemmatizer = WordNetLemmatizer()
    
    # Tokenize, lemmatize, and filter
    tokens = [lemmatizer.lemmatize(t) for t in text.split() 
              if t not in stop_words and len(t) > 2]
    
    return tokens


def calcSentiment_train(trainingFile):
    """
    Model training function using movie reviews.
    
    Trains a logistic regression classifier with:
    - Binary term presence features
    - Unigram and bigram analysis
    - Class balancing for skewed datasets
    - Regularization to prevent overfitting
    
    Args:
        trainingFile (str): Path to JSONL file with 'review' and 'sentiment' entries
    """
    global _vectorizer, _classifier
    
    # Load the training data
    reviews = []
    sentiments = []
    
    with open(trainingFile, 'r') as f:
        for line in f:
            data = json.loads(line)
            reviews.append(data['review'])
            sentiments.append(1 if data['sentiment'] == True else 0)
    
    # Process all reviews to get tokens
    processed_reviews = []
    for review in reviews:
        processed_reviews.append(' '.join(_tokenize_and_lemmatize(review)))
    
    # Create a vectorizer using our pre-processed text
    _vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
        binary=True,
        max_features=10000
    )
    
    # Transform the processed reviews into feature vectors
    X_train = _vectorizer.fit_transform(processed_reviews)
    
    # Create and train the classifier
    _classifier = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=200,
        solver='liblinear',
        random_state=42
    )
    
    # Train the model on vectorized features and sentiment labels
    _classifier.fit(X_train, sentiments)


def calcSentiment_test(review):
    """
    Sentiment prediction function for new reviews.
    
    Applies the trained model to classify input text. 
    Requires prior call to calcSentiment_train().
    
    Args:
        review (str): Raw movie review text
        
    Returns:
        bool: True for positive sentiment, False for negative
        
    Raises:
        RuntimeError: If model hasn't been trained first
    """
    global _vectorizer, _classifier
    
    # Check if model has been trained 
    if _vectorizer is None or _classifier is None:
        raise RuntimeError("Model has not been trained. Call calcSentiment_train first.")
    
    # Process input through full preprocessing pipeline
    processed_review = ' '.join(_tokenize_and_lemmatize(review))
    
    # Convert a numerical feature vector using trained vectorizer
    X_test = _vectorizer.transform([processed_review])
    
    # Predict sentiment (returns 1 for positive, 0 for negative)
    sentiment_score = _classifier.predict(X_test)[0]
    
    # Convert numeric prediction to boolean (True for positive, False for negative)
    return bool(sentiment_score)


def calcSentiment_train_from_data(reviews, sentiments):
    """
    Modified training function that accepts data directly instead of file path.
    
    Args:
        reviews (list): List of review texts
        sentiments (list): List of sentiment labels (True/False)
    """
    global _vectorizer, _classifier
    
    # Process all reviews to get tokens
    processed_reviews = []
    for review in reviews:
        processed_reviews.append(' '.join(_tokenize_and_lemmatize(review)))
    
    # Convert boolean sentiments to integers
    sentiment_labels = [1 if sent else 0 for sent in sentiments]
    
    # Create and fit vectorizer
    _vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
        binary=True,
        max_features=10000
    )
    
    X_train = _vectorizer.fit_transform(processed_reviews)
    
    # Train classifier
    _classifier = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=200,
        solver='liblinear',
        random_state=42
    )
    
    _classifier.fit(X_train, sentiment_labels)


def get_model_components():
    """
    Get the current model components for external use.
    
    Returns:
        tuple: (_vectorizer, _classifier) or (None, None) if not trained
    """
    return _vectorizer, _classifier


def is_model_trained():
    """
    Check if the model has been trained.
    
    Returns:
        bool: True if model is trained, False otherwise
    """
    return _vectorizer is not None and _classifier is not None
