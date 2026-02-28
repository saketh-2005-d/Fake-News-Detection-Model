"""
Fake News Detector - Usage Examples

This script demonstrates how to use the FakeNewsDetector class
for training, evaluation, and making predictions.
"""

from fake_news_detector import FakeNewsDetector
import pandas as pd
import numpy as np


def example_1_basic_training_and_evaluation():
    """
    Example 1: Basic model training and evaluation
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: BASIC TRAINING AND EVALUATION")
    print("="*70)
    
    # Initialize detector with XGBoost
    detector = FakeNewsDetector(model_type='xgboost', random_state=42)
    
    # Generate synthetic data
    X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    detector.feature_names = feature_names
    
    # Preprocess
    X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
    
    # Train
    detector.train(X_train_scaled, y_train)
    
    # Evaluate
    metrics = detector.evaluate(X_test_scaled, y_test)
    
    print("\n✓ Example 1 completed successfully!")


def example_2_compare_models():
    """
    Example 2: Compare different ensemble methods
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: COMPARING DIFFERENT ENSEMBLE METHODS")
    print("="*70)
    
    # Generate data once
    detector_temp = FakeNewsDetector()
    X_train, X_test, y_train, y_test, feature_names = detector_temp.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    
    X_train_scaled, X_test_scaled = detector_temp.preprocess_data(X_train, X_test, fit=True)
    
    # Train different models
    models = ['xgboost', 'random_forest', 'gradient_boosting']
    results = {}
    
    for model_type in models:
        print(f"\n{'─'*70}")
        detector = FakeNewsDetector(model_type=model_type)
        detector.feature_names = feature_names
        
        detector.train(X_train_scaled, y_train)
        metrics = detector.evaluate(X_test_scaled, y_test, verbose=False)
        results[model_type] = metrics
    
    # Compare results
    print(f"\n{'='*70}")
    print("COMPARISON RESULTS")
    print(f"{'='*70}")
    
    comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results.keys()],
        'Precision': [results[m]['precision'] for m in results.keys()],
        'Recall': [results[m]['recall'] for m in results.keys()],
        'F1-Score': [results[m]['f1'] for m in results.keys()],
        'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()]
    })
    
    print(comparison.to_string(index=False))
    
    best_model = comparison.loc[comparison['ROC-AUC'].idxmax(), 'Model']
    print(f"\n✓ Best model: {best_model} (ROC-AUC: {comparison['ROC-AUC'].max():.4f})")


def example_3_single_prediction():
    """
    Example 3: Make predictions on new articles
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: SINGLE ARTICLE PREDICTION")
    print("="*70)
    
    # Train a model
    detector = FakeNewsDetector(model_type='xgboost')
    X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    detector.feature_names = feature_names
    
    X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
    detector.train(X_train_scaled, y_train)
    
    # Example: Typical fake news article features
    fake_article = {
        'title_length': 120,
        'num_punctuation': 15,
        'num_uppercase': 45,
        'num_exclamation': 8,
        'avg_word_length': 4.5,
        'sentiment_score': 0.8,  # Very positive
        'claim_density': 0.95,    # High claims
        'source_credibility': 0.2,  # Low credibility
        'sharing_velocity': 85,     # High sharing
        'engagement_rate': 0.9     # High engagement
    }
    
    # Example: Typical real news article features
    real_article = {
        'title_length': 85,
        'num_punctuation': 5,
        'num_uppercase': 15,
        'num_exclamation': 1,
        'avg_word_length': 5.8,
        'sentiment_score': -0.1,   # Neutral
        'claim_density': 0.4,      # Low claims
        'source_credibility': 0.9,  # High credibility
        'sharing_velocity': 20,     # Low sharing
        'engagement_rate': 0.3     # Low engagement
    }
    
    print("\nTest Case 1: Suspicious Article (Likely Fake)")
    print("─" * 70)
    result1 = detector.predict_single(fake_article)
    print(f"Prediction: {result1['prediction']}")
    print(f"Confidence: {result1['confidence']:.4f} (or {result1['confidence']*100:.2f}%)")
    print(f"Fake Probability: {result1['fake_probability']:.4f}")
    print(f"Real Probability: {result1['real_probability']:.4f}")
    
    print("\n\nTest Case 2: Credible Article (Likely Real)")
    print("─" * 70)
    result2 = detector.predict_single(real_article)
    print(f"Prediction: {result2['prediction']}")
    print(f"Confidence: {result2['confidence']:.4f} (or {result2['confidence']*100:.2f}%)")
    print(f"Fake Probability: {result2['fake_probability']:.4f}")
    print(f"Real Probability: {result2['real_probability']:.4f}")
    
    print("\n✓ Example 3 completed successfully!")


def example_4_batch_prediction():
    """
    Example 4: Make predictions on multiple articles
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: BATCH PREDICTION ON MULTIPLE ARTICLES")
    print("="*70)
    
    # Train model
    detector = FakeNewsDetector(model_type='xgboost')
    X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    detector.feature_names = feature_names
    
    X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
    detector.train(X_train_scaled, y_train)
    
    # Get predictions on test set
    predictions, probabilities = detector.predict(X_test_scaled[:10], return_probability=True)
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'Prediction': ['FAKE' if p == 1 else 'REAL' for p in predictions],
        'Confidence': [max(probabilities[i], 1-probabilities[i]) for i in range(len(probabilities))],
        'Fake_Probability': probabilities,
        'Real_Probability': 1 - probabilities
    })
    
    print("\nBatch Predictions (First 10 Test Samples):")
    print("─" * 70)
    print(results_df.to_string(index=False))
    
    print(f"\n✓ Example 4 completed successfully!")


def example_5_model_persistence():
    """
    Example 5: Save and load trained models
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: MODEL SAVING AND LOADING")
    print("="*70)
    
    # Train and save model
    print("\nStep 1: Training and saving model...")
    detector1 = FakeNewsDetector(model_type='xgboost')
    X_train, X_test, y_train, y_test, feature_names = detector1.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    detector1.feature_names = feature_names
    
    X_train_scaled, X_test_scaled = detector1.preprocess_data(X_train, X_test, fit=True)
    detector1.train(X_train_scaled, y_train)
    
    metrics_before = detector1.evaluate(X_test_scaled, y_test, verbose=False)
    
    model_path = "c:/codes/EMFE ELA/models/fake_news_model_example.pkl"
    detector1.save_model(model_path)
    
    # Load model
    print("\nStep 2: Loading saved model...")
    detector2 = FakeNewsDetector()
    detector2.load_model(model_path)
    
    # Verify performance
    metrics_after = detector2.evaluate(X_test_scaled, y_test, verbose=False)
    
    print("\nStep 3: Verifying loaded model...")
    print("─" * 70)
    print(f"Original Model Accuracy:   {metrics_before['accuracy']:.4f}")
    print(f"Loaded Model Accuracy:     {metrics_after['accuracy']:.4f}")
    print(f"Match: {'✓' if abs(metrics_before['accuracy'] - metrics_after['accuracy']) < 1e-5 else '✗'}")
    
    print(f"\n✓ Example 5 completed successfully!")


def example_6_feature_importance():
    """
    Example 6: Analyze feature importance
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    # Train model
    detector = FakeNewsDetector(model_type='xgboost')
    X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
        n_samples=1000, test_size=0.2
    )
    detector.feature_names = feature_names
    
    X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
    detector.train(X_train_scaled, y_train)
    
    # Get feature importance
    importance = detector.get_feature_importance(top_n=10)
    
    print("\nTop 10 Most Important Features:")
    print("─" * 70)
    print(importance.to_string(index=False))
    
    print(f"\n✓ Example 6 completed successfully!")


def main():
    """
    Run all examples
    """
    print("\n" + "="*70)
    print("FAKE NEWS DETECTION MODEL - USAGE EXAMPLES")
    print("="*70)
    
    examples = [
        ("Basic Training and Evaluation", example_1_basic_training_and_evaluation),
        ("Compare Different Models", example_2_compare_models),
        ("Single Article Prediction", example_3_single_prediction),
        ("Batch Prediction", example_4_batch_prediction),
        ("Model Persistence (Save/Load)", example_5_model_persistence),
        ("Feature Importance Analysis", example_6_feature_importance),
    ]
    
    for name, example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"\n✗ Error in {name}: {str(e)}")
    
    print("\n" + "="*70)
    print("✓ ALL EXAMPLES COMPLETED!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
