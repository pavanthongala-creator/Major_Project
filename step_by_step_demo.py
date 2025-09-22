#!/usr/bin/env python
"""
STEP-BY-STEP DEMONSTRATION: How ML Fraud Detection Works
========================================================

This script shows you EXACTLY how the ML system works, step by step.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("STEP-BY-STEP: HOW ML FRAUD DETECTION WORKS")
print("=" * 60)

# STEP 1: SHOW THE RAW DATA
print("\nSTEP 1: THE TRAINING DATA")
print("-" * 30)

# This is what your training data looks like
training_data = [
    # Legitimate jobs
    {"title": "Software Engineer", "description": "Join our team to develop web applications", "salary": 100000, "is_fraud": 0},
    {"title": "Data Scientist", "description": "Analyze data and build machine learning models", "salary": 120000, "is_fraud": 0},
    {"title": "Marketing Manager", "description": "Lead marketing campaigns for our products", "salary": 80000, "is_fraud": 0},
    
    # Fraudulent jobs  
    {"title": "URGENT!!! Work from Home - Make $5000 weekly!!!", "description": "AMAZING opportunity! Make HUGE money! NO experience needed! Send $50 fee!", "salary": 260000, "is_fraud": 1},
    {"title": "Easy Money!!! $100/hour guaranteed!!!", "description": "Just 2 hours daily! GUARANTEED income! Wire $100 activation fee!", "salary": 200000, "is_fraud": 1},
    {"title": "FREE laptop + $3000 weekly!!!", "description": "Get FREE laptop! Earn $3000 weekly! Send SSN and bank details!", "salary": 156000, "is_fraud": 1},
]

df = pd.DataFrame(training_data)
print("Training dataset:")
print(df)
print(f"\nDataset size: {len(df)} job postings")
print(f"Fraudulent jobs: {df['is_fraud'].sum()} ({df['is_fraud'].mean():.1%})")

# STEP 2: FEATURE EXTRACTION
print("\n\nSTEP 2: CONVERTING TEXT TO NUMBERS")
print("-" * 40)

# Combine text fields
text_data = df['title'] + " " + df['description']
print("Combined text data:")
for i, text in enumerate(text_data):
    fraud_label = "FRAUD" if df.iloc[i]['is_fraud'] else "LEGIT"
    print(f"{i+1}. [{fraud_label}] {text[:60]}...")

# Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=20)  # Only 20 features for demo
text_features = vectorizer.fit_transform(text_data).toarray()

print(f"\nTF-IDF Features (shape: {text_features.shape}):")
print("Feature names:", vectorizer.get_feature_names_out()[:10], "...")
print("First job features:", text_features[0][:10], "...")

# Add numerical features
numerical_features = np.array([
    [row['salary'], len(row['title']), row['title'].count('!')] 
    for _, row in df.iterrows()
])

print(f"\nNumerical features (salary, title_length, exclamation_count):")
for i, features in enumerate(numerical_features):
    fraud_label = "FRAUD" if df.iloc[i]['is_fraud'] else "LEGIT"
    print(f"{i+1}. [{fraud_label}] {features}")

# Combine all features
X = np.hstack([text_features, numerical_features])
y = df['is_fraud'].values

print(f"\nFinal feature matrix shape: {X.shape}")
print(f"Labels: {y}")

# STEP 3: MODEL TRAINING
print("\n\nSTEP 3: TRAINING THE ML MODEL")
print("-" * 35)

# Train a Random Forest model
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X, y)

print("Model trained successfully!")

# Check feature importance
feature_importance = model.feature_importances_
important_features = list(vectorizer.get_feature_names_out()) + ['salary', 'title_length', 'exclamation_count']

print("\nMost important features for fraud detection:")
for i, importance in enumerate(feature_importance):
    if importance > 0.1:  # Only show important features
        print(f"  {important_features[i]}: {importance:.3f}")

# STEP 4: MAKING PREDICTIONS
print("\n\nSTEP 4: TESTING PREDICTIONS")
print("-" * 30)

# Test on the same data (just for demo)
predictions = model.predict(X)
probabilities = model.predict_proba(X)

print("Prediction results:")
for i, (pred, prob, actual) in enumerate(zip(predictions, probabilities, y)):
    fraud_prob = prob[1] * 100  # Probability of fraud
    status = "✓" if pred == actual else "✗"
    result = "FRAUD" if pred else "LEGIT"
    print(f"{i+1}. {status} Predicted: {result} ({fraud_prob:.1f}% fraud risk) | Actual: {'FRAUD' if actual else 'LEGIT'}")

accuracy = accuracy_score(y, predictions)
print(f"\nModel Accuracy: {accuracy:.1%}")

# STEP 5: REAL-TIME PREDICTION
print("\n\nSTEP 5: REAL-TIME FRAUD DETECTION")
print("-" * 40)

def predict_new_job(title, description, salary):
    """Predict if a new job posting is fraudulent"""
    
    # Prepare the data
    new_text = title + " " + description
    new_text_features = vectorizer.transform([new_text]).toarray()
    new_numerical_features = np.array([[salary, len(title), title.count('!')]])
    new_X = np.hstack([new_text_features, new_numerical_features])
    
    # Make prediction
    prediction = model.predict(new_X)[0]
    probability = model.predict_proba(new_X)[0][1]
    
    return {
        'is_fraud': bool(prediction),
        'fraud_probability': probability,
        'risk_level': 'HIGH' if probability > 0.7 else 'MEDIUM' if probability > 0.3 else 'LOW'
    }

# Test with new job postings
test_jobs = [
    ("Python Developer", "Looking for experienced Python developer for our startup", 95000),
    ("MAKE MONEY FAST!!!", "Earn $1000 daily!!! Send $25 registration fee NOW!!!", 365000)
]

for title, description, salary in test_jobs:
    result = predict_new_job(title, description, salary)
    
    print(f"\nJob: '{title}'")
    print(f"Salary: ${salary:,}")
    print(f"Prediction: {'FRAUDULENT' if result['is_fraud'] else 'LEGITIMATE'}")
    print(f"Fraud Risk: {result['fraud_probability']:.1%} ({result['risk_level']})")

print("\n" + "=" * 60)
print("SUMMARY: HOW THE SYSTEM WORKS")
print("=" * 60)

print("""
1. TRAINING DATA: We need job postings labeled as fraud/legitimate
   - In demo: 6 sample jobs (3 legit, 3 fraud)
   - In production: Thousands of real job postings with manual labels

2. FEATURE EXTRACTION: Convert text to numbers ML can understand
   - TF-IDF: Converts words to numerical features
   - Numerical: Salary, text length, suspicious patterns

3. MODEL TRAINING: Algorithm learns patterns from labeled data
   - Finds which features indicate fraud
   - Builds mathematical model to make predictions

4. REAL-TIME PREDICTION: Apply trained model to new job postings
   - Extract same features from new job
   - Use model to predict fraud probability
   - Return result with confidence score

The key insight: The model learned that words like "URGENT", "GUARANTEED", 
high exclamation marks, and unrealistic salaries are fraud indicators!
""")

print("\nTo use with REAL data:")
print("1. Collect actual job postings from your database")
print("2. Have humans label them as fraudulent/legitimate") 
print("3. Train model on this real data")
print("4. Deploy for automatic fraud detection")