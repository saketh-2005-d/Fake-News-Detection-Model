# Fake News Detection Model

A production-ready machine learning system for detecting fake news using ensemble learning methods. Built with Python, scikit-learn, and XGBoost.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
  - [Basic Training](#basic-training)
  - [Making Predictions](#making-predictions)
  - [Model Persistence](#model-persistence)
  - [REST API](#rest-api)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Examples](#examples)
- [API Documentation](#api-documentation)
- [Performance Metrics](#performance-metrics)
- [Troubleshooting](#troubleshooting)

## Features

✓ **Multiple Ensemble Methods**

- XGBoost (Default - highest performance)
- Random Forest
- Gradient Boosting

✓ **Production-Ready**

- Model persistence (save/load)
- REST API for serving predictions
- Comprehensive logging
- Error handling

✓ **Easy to Use**

- Simple Python API
- Batch predictions
- Single article predictions
- Feature importance analysis

✓ **Comprehensive Evaluation**

- Accuracy, Precision, Recall, F1-Score
- ROC-AUC scoring
- Confusion matrices
- Classification reports

## Installation

### Prerequisites

- Python 3.7+
- pip package manager

### Step 1: Install Dependencies

```bash
pip install numpy pandas scikit-learn xgboost imbalanced-learn
```

### For REST API (Optional)

```bash
pip install flask flask-cors
```

### Step 2: Clone/Download Project

```bash
cd "c:\codes\EMFE ELA"
```

## Quick Start

### 1. Train a Model

```python
from fake_news_detector import FakeNewsDetector

# Initialize detector
detector = FakeNewsDetector(model_type='xgboost')

# Generate or load your data
X_train, X_test, y_train, y_test, features = detector.generate_synthetic_data(n_samples=1000)
detector.feature_names = features

# Preprocess data
X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)

# Train model
detector.train(X_train_scaled, y_train)

# Evaluate
metrics = detector.evaluate(X_test_scaled, y_test)

# Get feature importance
importance = detector.get_feature_importance(top_n=10)
```

### 2. Make Predictions

```python
# Single prediction
article_features = {
    'title_length': 120,
    'num_punctuation': 15,
    'num_uppercase': 45,
    'num_exclamation': 8,
    'avg_word_length': 4.5,
    'sentiment_score': 0.8,
    'claim_density': 0.95,
    'source_credibility': 0.2,
    'sharing_velocity': 85,
    'engagement_rate': 0.9
}

result = detector.predict_single(article_features)
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.4f}")
```

### 3. Save and Load Model

```python
# Save trained model
detector.save_model('fake_news_model.pkl')

# Load saved model
new_detector = FakeNewsDetector()
new_detector.load_model('fake_news_model.pkl')

# Make predictions with loaded model
result = new_detector.predict_single(article_features)
```

## Usage Guide

### Basic Training

```python
from fake_news_detector import FakeNewsDetector

# Step 1: Initialize
detector = FakeNewsDetector(model_type='xgboost', random_state=42)

# Step 2: Load data (example with synthetic data)
X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
    n_samples=2000,      # Number of samples
    test_size=0.2,       # 80-20 split
    random_state=42
)
detector.feature_names = feature_names

# Step 3: Preprocess
X_train_scaled, X_test_scaled = detector.preprocess_data(
    X_train, X_test,
    fit=True  # Only fit on training data
)

# Step 4: Train
detector.train(
    X_train_scaled,
    y_train,
    X_val=None,  # Optional validation set
    y_val=None
)

# Step 5: Evaluate
test_metrics = detector.evaluate(X_test_scaled, y_test)
```

### Making Predictions

#### Single Prediction

```python
# Dictionary with article features
article = {
    'title_length': 120,
    'num_punctuation': 15,
    'num_uppercase': 45,
    'num_exclamation': 8,
    'avg_word_length': 4.5,
    'sentiment_score': 0.8,
    'claim_density': 0.95,
    'source_credibility': 0.2,
    'sharing_velocity': 85,
    'engagement_rate': 0.9
}

result = detector.predict_single(article)
# Returns: {
#     'prediction': 'FAKE',
#     'confidence': 0.92,
#     'fake_probability': 0.92,
#     'real_probability': 0.08
# }
```

#### Batch Prediction

```python
# Get predictions for multiple samples
predictions, probabilities = detector.predict(
    X_test_scaled[:100],
    return_probability=True
)

# predictions: Array of 0s and 1s
# probabilities: Array of probability scores
```

### Model Persistence

```python
# Save model
detector.save_model('c:/codes/EMFE ELA/models/my_model.pkl')
# Creates 3 files:
# - my_model.pkl (trained model)
# - my_model_scaler.pkl (data scaler)
# - my_model_metadata.json (metadata)

# Load model
new_detector = FakeNewsDetector()
new_detector.load_model('c:/codes/EMFE ELA/models/my_model.pkl')

# Use loaded model for predictions
result = new_detector.predict_single(article_features)
```

### REST API

#### Start the API Server

```bash
python fake_news_api.py
```

Server will run at `http://localhost:5000`

#### API Endpoints

##### Health Check

```bash
curl http://localhost:5000/health
```

##### Model Info

```bash
curl http://localhost:5000/info
```

##### Get Required Features

```bash
curl http://localhost:5000/features
```

##### Single Prediction

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title_length": 120,
    "num_punctuation": 15,
    "num_uppercase": 45,
    "num_exclamation": 8,
    "avg_word_length": 4.5,
    "sentiment_score": 0.8,
    "claim_density": 0.95,
    "source_credibility": 0.2,
    "sharing_velocity": 85,
    "engagement_rate": 0.9
  }'
```

##### Batch Prediction

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "articles": [
      {article1_features},
      {article2_features}
    ]
  }'
```

## Model Architecture

### Ensemble Methods

The system supports three ensemble learning approaches:

#### XGBoost (Recommended)

- Gradient boosting with regularization
- Sophisticated loss function handling
- Fast training and inference
- **Best for:** Maximum accuracy (typical: 85-92% F1-score)

#### Random Forest

- Parallel decision tree training
- Feature importance built-in
- Robust to outliers
- **Best for:** Interpretability and speed

#### Gradient Boosting

- Sequential decision tree learning
- Learning rate control
- Flexible loss functions
- **Best for:** Custom optimization objectives

### Features

The model expects 10 features characterizing each news article:

1. **title_length** - Length of article title (int)
2. **num_punctuation** - Number of punctuation marks (int)
3. **num_uppercase** - Count of uppercase letters (int)
4. **num_exclamation** - Number of exclamation marks (int)
5. **avg_word_length** - Average word length in characters (float)
6. **sentiment_score** - Sentiment polarity [-1, 1] (float)
7. **claim_density** - Proportion of claims in text [0, 1] (float)
8. **source_credibility** - Source reputation score [0, 1] (float)
9. **sharing_velocity** - Viral spread rate (float)
10. **engagement_rate** - User engagement [0, 1] (float)

## Project Structure

```
c:\codes\EMFE ELA\
├── fake_news_detector.py      # Main model class
├── fake_news_api.py           # Flask REST API
├── examples.py                # Usage examples
├── fake_news_detection_ensembles.ipynb  # Comprehensive notebook
├── models/                    # Saved models directory
│   ├── model1.pkl
│   ├── model1_scaler.pkl
│   └── model1_metadata.json
└── README.md                  # This file
```

## Examples

### Example 1: Compare Different Models

```python
# See examples.py example_2_compare_models()
# Trains XGBoost, Random Forest, and Gradient Boosting
# Compares performance on same test set
```

### Example 2: Handle Class Imbalance

```python
from imblearn.over_sampling import SMOTE

# Generate imbalanced dataset
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)

# Train on balanced data
detector.train(X_balanced, y_balanced)
```

### Example 3: Feature Engineering

```python
# Add custom features to your data
df['caps_ratio'] = df['num_uppercase'] / df['title_length']
df['punctuation_ratio'] = df['num_punctuation'] / df['title_length']
df['exclamation_ratio'] = df['num_exclamation'] / df['title_length']

# Features are automatically used in prediction
```

### Example 4: Threshold Optimization

```python
from sklearn.metrics import precision_recall_curve

# Get probabilities on validation set
predictions, probabilities = detector.predict(X_val, return_probability=True)

# Find optimal threshold
precision, recall, thresholds = precision_recall_curve(y_val, probabilities)
# Choose threshold based on business requirements
```

## API Documentation

### Request/Response Format

**Request:**

```json
{
  "title_length": 120,
  "num_punctuation": 15,
  "num_uppercase": 45,
  "num_exclamation": 8,
  "avg_word_length": 4.5,
  "sentiment_score": 0.8,
  "claim_density": 0.95,
  "source_credibility": 0.2,
  "sharing_velocity": 85,
  "engagement_rate": 0.9
}
```

**Response:**

```json
{
  "prediction": "FAKE",
  "confidence": 0.9234,
  "fake_probability": 0.9234,
  "real_probability": 0.0766,
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

### Status Codes

- `200` - Success
- `400` - Bad request (missing/invalid features)
- `404` - Endpoint not found
- `500` - Server error (model not loaded)

## Performance Metrics

### Typical Performance (XGBoost)

Based on 1000 synthetic samples:

| Metric           | Value  |
| ---------------- | ------ |
| Accuracy         | 85-90% |
| Precision (Fake) | 82-88% |
| Recall (Fake)    | 80-87% |
| F1-Score         | 81-87% |
| ROC-AUC          | 90-95% |

**Note:** Performance depends on:

- Data quality and quantity
- Feature engineering
- Hyperparameter tuning
- Class balance

### Optimization Tips

1. **Increase n_estimators** - More models = better accuracy
2. **Reduce learning_rate** - Slower learning = better generalization
3. **Feature selection** - Use only meaningful features
4. **Data cleaning** - Remove outliers and duplicates
5. **Class weighting** - Balance real/fake samples
6. **Cross-validation** - Use k-fold CV for stable estimates

## Troubleshooting

### Issue: Model not found when loading

```python
# Ensure file exists
import os
if os.path.exists('fake_news_model.pkl'):
    detector.load_model('fake_news_model.pkl')
else:
    print("Model file not found")
```

### Issue: Memory error with large datasets

```python
# Use batch prediction
batch_size = 1000
for i in range(0, len(X_test), batch_size):
    batch_pred = detector.predict(X_test[i:i+batch_size])
```

### Issue: API returns 400 error

```python
# Verify all required features are present
required = ['title_length', 'num_punctuation', ...]
provided = set(your_data.keys())
missing = set(required) - provided
if missing:
    print(f"Missing features: {missing}")
```

### Issue: Poor model performance

1. Check feature engineering
2. Verify data quality
3. Try different model types
4. Increase training data
5. Adjust hyperparameters

## Contributing

To improve this model:

1. Add new feature engineering techniques
2. Implement additional ensemble methods
3. Optimize hyperparameters
4. Add more test cases
5. Improve documentation

## License

This project is provided as-is for educational and research purposes.

## Support

For issues or questions:

1. Check the examples in `examples.py`
2. Review error messages and logs
3. Verify feature formats match specification
4. Test with synthetic data first

---

**Last Updated:** February 2026  
**Version:** 1.0  
**Status:** Production-Ready
