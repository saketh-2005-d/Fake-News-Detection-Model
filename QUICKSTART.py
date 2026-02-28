"""
QUICK START GUIDE - Fake News Detection Model

This guide helps you get started in 5 minutes!
"""

# ============================================================================
# STEP 1: INSTALL DEPENDENCIES (Run once)
# ============================================================================

"""
Open PowerShell and run:

    pip install -r requirements.txt

Or manually install:

    pip install numpy pandas scikit-learn xgboost
"""

# ============================================================================
# STEP 2: TRAIN YOUR FIRST MODEL (2 minutes)
# ============================================================================

from fake_news_detector import FakeNewsDetector

# Initialize
print("Step 1: Creating detector...")
detector = FakeNewsDetector(model_type='xgboost')

# Generate sample data
print("Step 2: Generating sample data...")
X_train, X_test, y_train, y_test, features = detector.generate_synthetic_data(n_samples=500)
detector.feature_names = features

# Preprocess
print("Step 3: Preprocessing data...")
X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)

# Train
print("Step 4: Training model...")
detector.train(X_train_scaled, y_train)

# Evaluate
print("Step 5: Evaluating model...")
metrics = detector.evaluate(X_test_scaled, y_test)

print("\n✓ SUCCESS! Your model is trained and ready to use!")

# ============================================================================
# STEP 3: MAKE YOUR FIRST PREDICTION (1 minute)
# ============================================================================

# Define features for an article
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

# Predict
result = detector.predict_single(article)

print("\nPREDICTION RESULT:")
print(f"  Article Type: {result['prediction']}")
print(f"  Confidence: {result['confidence']*100:.2f}%")
print(f"  Fake Probability: {result['fake_probability']*100:.2f}%")
print(f"  Real Probability: {result['real_probability']*100:.2f}%")

# ============================================================================
# STEP 4: SAVE YOUR MODEL (30 seconds)
# ============================================================================

detector.save_model('my_fake_news_model.pkl')
print("\n✓ Model saved successfully!")

# ============================================================================
# STEP 5: LOAD AND USE SAVED MODEL (30 seconds)
# ============================================================================

new_detector = FakeNewsDetector()
new_detector.load_model('my_fake_news_model.pkl')

# Use it to make predictions
result = new_detector.predict_single(article)
print(f"\nLoaded model prediction: {result['prediction']}")

# ============================================================================
# NEXT STEPS
# ============================================================================

"""
Now that you have a working model, try:

1. Run all examples:
       python examples.py

2. Start the REST API:
       python fake_news_api.py
   Then use: curl http://localhost:5000/health

3. Train with your own data:
       - Replace generate_synthetic_data() with your dataset
       - Adjust feature names to match your columns

4. Try different models:
       detector = FakeNewsDetector(model_type='random_forest')
       detector = FakeNewsDetector(model_type='gradient_boosting')

5. Customize predictions:
       # Get batch predictions
       predictions, probabilities = detector.predict(X_test_scaled)
       
       # Get feature importance
       importance = detector.get_feature_importance(top_n=10)
       print(importance)

6. Deploy to production:
       # See fake_news_api.py for REST API deployment
       # See README.md for detailed deployment guide

For more information, see README.md
"""

# ============================================================================
# FEATURE DESCRIPTIONS
# ============================================================================

"""
Here's what each feature means:

1. title_length
   - Length of the article title in characters
   - Typical range: 10-150
   - Fake news often has extreme lengths (very long or very short)

2. num_punctuation
   - Total number of punctuation marks
   - Typical range: 0-20
   - Fake news tends to use more punctuation

3. num_uppercase
   - Count of uppercase letters
   - Typical range: 0-50
   - Fake news often uses excessive caps

4. num_exclamation
   - Number of exclamation marks
   - Typical range: 0-10
   - Fake news is more sensational

5. avg_word_length
   - Average length of words in characters
   - Typical range: 3-8
   - Real news uses more varied vocabulary

6. sentiment_score
   - Overall sentiment of the text
   - Range: -1 (very negative) to 1 (very positive)
   - Fake news tends to be more extreme

7. claim_density
   - Proportion of sentences containing claims
   - Range: 0-1
   - Fake news has more unsubstantiated claims

8. source_credibility
   - Credibility score of the news source
   - Range: 0-1 (0=unknown, 1=highly credible)
   - Real news comes from credible sources

9. sharing_velocity
   - How fast the article is shared on social media
   - Range: 0-100 (shares per hour)
   - Fake news spreads faster

10. engagement_rate
    - User engagement with the article
    - Range: 0-1
    - Fake news gets more emotional engagement

EXAMPLE PROFILES:

FAKE NEWS ARTICLE:
- Long, sensational title
- Many punctuation marks and caps
- High sentiment (very positive or negative)
- Low source credibility
- High sharing velocity and engagement
- Many bold claims

REAL NEWS ARTICLE:
- Moderate title length
- Minimal punctuation
- Neutral sentiment
- High source credibility
- Measured sharing/engagement
- Few unsubstantiated claims
"""

# ============================================================================
# COMMON TASKS
# ============================================================================

"""
COMPARE MODELS:
    from examples import example_2_compare_models
    example_2_compare_models()

ANALYZE FEATURE IMPORTANCE:
    from examples import example_6_feature_importance
    example_6_feature_importance()

HANDLE CLASS IMBALANCE:
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    detector.train(X_train_bal, y_train_bal)

BATCH PREDICTIONS WITH PROBABILITY:
    predictions, probabilities = detector.predict(X_test_scaled, return_probability=True)
    print(predictions)
    print(probabilities)

EXPORT RESULTS TO CSV:
    import pandas as pd
    results_df = pd.DataFrame({
        'prediction': predictions,
        'probability': probabilities
    })
    results_df.to_csv('predictions.csv', index=False)
"""

print("\n" + "="*70)
print("QUICK START COMPLETE!")
print("="*70)
print("\nYour fake news detector is ready!")
print("Next: Run 'python examples.py' to see more examples")
print("\nFor detailed info, see README.md")
print("="*70 + "\n")
