"""
Evaluation utilities for sentiment analysis models.

This module provides functions for evaluating sentiment analysis models using
various metrics and cross-validation techniques.
"""

import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from sentiment_core import calcSentiment_test, calcSentiment_train_from_data, _tokenize_and_lemmatize


def evaluate_model_holdout(trainingFile, test_size=0.2, random_state=42):
    """
    Evaluate model using train-test split approach
    
    Args:
        trainingFile (str): Path to JSONL training data
        test_size (float): Proportion of data for testing (default 0.2)
        random_state (int): Random seed for reproducibility
    
    Returns:
        tuple: (metrics_dict, y_test, y_pred)
    """
    # Load all data
    reviews = []
    sentiments = []
    
    with open(trainingFile, 'r') as f:
        for line in f:
            data = json.loads(line)
            reviews.append(data['review'])
            sentiments.append(data['sentiment'])
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        reviews, sentiments, test_size=test_size, random_state=random_state, stratify=sentiments
    )
    
    # Train model on training set
    calcSentiment_train_from_data(X_train, y_train)
    
    # Make predictions on test set
    y_pred = [calcSentiment_test(review) for review in X_test]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    return metrics, y_test, y_pred


def cross_validate_model(trainingFile, cv_folds=5):
    """
    Perform k-fold cross validation
    
    Args:
        trainingFile (str): Path to JSONL training data
        cv_folds (int): Number of cross-validation folds
    
    Returns:
        dict: Cross-validation scores
    """
    # Load data
    reviews = []
    sentiments = []
    
    with open(trainingFile, 'r') as f:
        for line in f:
            data = json.loads(line)
            reviews.append(data['review'])
            sentiments.append(1 if data['sentiment'] else 0)
    
    # Process reviews
    processed_reviews = []
    for review in reviews:
        processed_reviews.append(' '.join(_tokenize_and_lemmatize(review)))
    
    # Create vectorizer and transform data
    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
        binary=True,
        max_features=10000
    )
    
    X = vectorizer.fit_transform(processed_reviews)
    
    # Create classifier
    classifier = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=200,
        solver='liblinear',
        random_state=42
    )
    
    # Perform cross-validation
    cv_scores = cross_val_score(classifier, X, sentiments, cv=cv_folds, scoring='accuracy')
    cv_f1_scores = cross_val_score(classifier, X, sentiments, cv=cv_folds, scoring='f1')
    
    return {
        'cv_accuracy_scores': cv_scores,
        'cv_accuracy_mean': cv_scores.mean(),
        'cv_accuracy_std': cv_scores.std(),
        'cv_f1_scores': cv_f1_scores,
        'cv_f1_mean': cv_f1_scores.mean(),
        'cv_f1_std': cv_f1_scores.std()
    }


def analyze_feature_importance(top_n=20):
    """
    Analyze which features (words/ngrams) are most important for classification
    
    Args:
        top_n (int): Number of top features to display
    """
    from sentiment_core import get_model_components
    
    _vectorizer, _classifier = get_model_components()
    
    if _vectorizer is None or _classifier is None:
        raise RuntimeError("Model has not been trained yet.")
    
    # Get feature names and coefficients
    feature_names = _vectorizer.get_feature_names_out()
    coefficients = _classifier.coef_[0]
    
    # Get top positive and negative features
    feature_importance = list(zip(feature_names, coefficients))
    
    # Sort by coefficient value
    positive_features = sorted(feature_importance, key=lambda x: x[1], reverse=True)[:top_n]
    negative_features = sorted(feature_importance, key=lambda x: x[1])[:top_n]
    
    print(f"Top {top_n} features for POSITIVE sentiment:")
    for feature, coef in positive_features:
        print(f"  {feature}: {coef:.4f}")
    
    print(f"\nTop {top_n} features for NEGATIVE sentiment:")
    for feature, coef in negative_features:
        print(f"  {feature}: {coef:.4f}")


def comprehensive_evaluation(trainingFile):
    """
    Run comprehensive evaluation including multiple metrics and visualizations
    
    Args:
        trainingFile (str): Path to JSONL training data
        
    Returns:
        tuple: (metrics, cv_results)
    """
    from sentiment_core import calcSentiment_train
    
    print("=== COMPREHENSIVE MODEL EVALUATION ===\n")
    
    # 1. Holdout validation
    print("1. HOLDOUT VALIDATION (80% train, 20% test)")
    print("-" * 50)
    metrics, y_test, y_pred = evaluate_model_holdout(trainingFile)
    
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    
    # Display detailed classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    # 2. Cross-validation
    print("\n2. CROSS-VALIDATION (5-fold)")
    print("-" * 50)
    cv_results = cross_validate_model(trainingFile)
    
    print(f"CV Accuracy: {cv_results['cv_accuracy_mean']:.4f} (±{cv_results['cv_accuracy_std']:.4f})")
    print(f"CV F1-Score: {cv_results['cv_f1_mean']:.4f} (±{cv_results['cv_f1_std']:.4f})")
    print(f"Individual fold accuracies: {cv_results['cv_accuracy_scores']}")
    
    # 3. Feature importance analysis
    print("\n3. FEATURE IMPORTANCE ANALYSIS")
    print("-" * 50)
    # First train the model on full dataset to analyze features
    calcSentiment_train(trainingFile)
    analyze_feature_importance(15)
    
    return metrics, cv_results


def test_on_sample_reviews():
    """
    Test the model on some sample reviews to see qualitative performance
    """
    from sentiment_core import calcSentiment_test
    
    print("\n4. QUALITATIVE TESTING")
    print("-" * 50)
    
    sample_reviews = [
        "This movie was absolutely fantastic! Great acting and amazing plot.",
        "Terrible movie. Boring and poorly written. Waste of time.",
        "The film was okay, nothing special but not terrible either.",
        "Outstanding cinematography and brilliant performances by all actors.",
        "I fell asleep halfway through. Very disappointing.",
        "Mixed feelings about this one. Some good parts, some bad.",
        "in , \" the muse \" albert brooks plays steven phillips , a hollywood screenwriter who after winning a humanitarian award for his work is dumped by his studio . \nthey claim that he's lost his edge and his agent is quick to agree with them . \nhe knows that he needs to write something fresh and original and quick or else his career will be over . \nso he turns to his \" best \" friend , jack ( jeff bridges ) another screenwriter who's enjoyed success after success . \non the way over to jack's house steven sees jack helping an attractive woman ( sharon stone ) into a cab and begins to think : is he having an affair ? \nwhen confronted , jack relunctently tells him that this mystery woman is , in fact , a muse , a mythological figure who is believed to have inspired all creativity , and has helped him garner his success . \n \" she doesn't do any actual writing , \" he is told , \" but inspires you . \" \nsteven is excited by what he's hearing and asks jack to call her up to see if she'll take steven on as a new client . \njack arranges a meeting between the two and suggests that steven bring her a present , preferably something from tiffany's . \nafter the meeting the muse , sarah decides to take on steven , but at a price : she wants a suite at the four seasons and wants steven to perform odd tasks for her ( like bringing her salads in the middle of the night . ) \nsteven's wife ( andy macdowell ) sees him at a food store and questions him about why he has tampons in his wagon . \nsteven confesses everything and , although at first suspicious , she later allows sarah to move into their guest room and eventually into their life . \nthe only question for steven is if the muse is worth all the trouble he's going through for her . \nand that's a question only time will tell . \n \" the muse \" is albert brooks' sixth film as writer/director/actor ( he co-wrote with monica johnson ) and although it's a good movie it's not up to the level of his best works ( \" defending your life \" and \" mother \" ) . \nthe problem lies in the script , and for a movie that relies on its dialogue for its humor , there aren't nearly as many laughs as they are chuckles despite a few good one-liners . \nit has a great premise but doesn't deliver up to it's full potential . \nbut , i like albert brooks in this film and i think that we can all identify with steven phillips a little bit . \nhe may whine and complain , but he just wants to support his family and be happy . \nand i like sharon stone in this movie too ; it's a nice change of pace for her . \nand i also enjoyed the cameos featuring the likes of rob reiner , james cameron and martin scorsese . \nand although \" the muse \" doesn't have as much to say about hollywood as robert altman's \" the player \" i still left the theater feeling good . \nand that's something i wish i got out of more movies .",
        "can a horror movie truly be called a horror movie if it has no scares , suspense , or even eerie elements ? \ni think not , but that's what children of the corn 666 : issac's return wants us to believe . \nthe sixth installment in the horrible , worn out series is by far the worst to date . \nunlike the other five chapters , children of the corn 666 is a confusing , brainless thriller that takes the psychological horror route rather than slasher horror , but either way , none of these movies are the least bit scary . \nthe film follows hannah ( natalie ramsey ) a teen looking for her mother in gatlin , nebraska , on the eve of her 21st birthday . \nwhat starts out as a daughter in desperate search of her long lost mother turns into the story of hannah being the first daughter of the children of the corn , who roam the cornfields looking for adults to murder . \nthat's about all that's understandable in the film , as after we learn this much , issac ( john franklin ) who led the children of the corn in a previous chapter , now an older , strange man , is looking for hannah to fulfill his prophecy . \nand this is supposed to make sense . \nreally . \nfrom the start the film is unclear of where its going , not developing any characters or throwing any concrete plot details across the table , constantly introducing new characters without personalities or the slightest hint of an individuality , and sub plots that have nothing to do with what seems to the main focus of the film . \nthe film runs at a short 78 minutes , but it seems to be more in the vicinity of two hours , as the bleak , slow pacing makes children of the corn 666 : issac's return excruciatingly boring . \nplot holes are everywhere in tim sulka and john franklin's unbelievably horrible script , as nothing is accomplished or clear when the film reaches its conclusion . \neveryone and everything involved with children of the corn 666 : issac's return , namely writers john franklin and tim sulka , along with director kari skogland , should crawl under a rock , and hope no one sees their horrible work of trash . \nthe bottom line : horrible , horrible , horrible . \nanother attempt to revive this worn out genre falls flat . \nand what's with that title ? \nthe devil has nothing to do whatsoever with this film . \nlet's pray that this is the finale in one of the worst current film series . \none of the worst horror films in years ."
    ]
    
    for review in sample_reviews:
        prediction = calcSentiment_test(review)
        sentiment_text = "POSITIVE" if prediction else "NEGATIVE"
        print(f"Review: \"{review[:60]}{'...' if len(review) > 60 else ''}\"")
        print(f"Predicted: {sentiment_text}\n")
