"""
Fake News Detection Model
A production-ready fake news detection system using ensemble learning methods.

Features:
- Multiple ensemble algorithms (Random Forest, XGBoost, Gradient Boosting)
- Feature engineering and preprocessing
- Model training, evaluation, and serialization
- Easy-to-use prediction interface
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
from datetime import datetime
from pathlib import Path

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


class FakeNewsDetector:
    """
    Fake News Detection Model using Ensemble Learning.
    
    This class handles:
    - Data preprocessing and feature engineering
    - Model training with multiple algorithms
    - Model evaluation and validation
    - Prediction on new samples
    - Model persistence (save/load)
    """
    
    def __init__(self, model_type='xgboost', random_state=42):
        """
        Initialize the Fake News Detector.
        
        Args:
            model_type (str): Type of model ('xgboost', 'random_forest', 'gradient_boosting')
            random_state (int): Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.training_history = {}
        self.is_trained = False
        
        print(f"✓ Fake News Detector initialized with {model_type} algorithm")
    
    def generate_synthetic_data(self, n_samples=1000, test_size=0.2, random_state=42):
        """
        Generate synthetic fake news dataset for demonstration.
        
        Args:
            n_samples (int): Number of samples to generate
            test_size (float): Proportion of data for testing
            random_state (int): Random seed
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, feature_names)
        """
        np.random.seed(random_state)
        
        # Generate features that correlate with fake news
        data = {
            'title_length': np.random.randint(10, 150, n_samples),
            'num_punctuation': np.random.randint(0, 20, n_samples),
            'num_uppercase': np.random.randint(0, 50, n_samples),
            'num_exclamation': np.random.randint(0, 10, n_samples),
            'avg_word_length': np.random.uniform(3, 8, n_samples),
            'sentiment_score': np.random.uniform(-1, 1, n_samples),
            'claim_density': np.random.uniform(0, 1, n_samples),
            'source_credibility': np.random.uniform(0, 1, n_samples),
            'sharing_velocity': np.random.uniform(0, 100, n_samples),
            'engagement_rate': np.random.uniform(0, 1, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Create target variable with patterns
        fake_score = (
            (df['num_punctuation'] > df['num_punctuation'].median()) * 0.2 +
            (df['num_uppercase'] > df['num_uppercase'].median()) * 0.2 +
            (df['source_credibility'] < df['source_credibility'].quantile(0.3)) * 0.3 +
            (df['sharing_velocity'] > df['sharing_velocity'].median()) * 0.2 +
            (df['num_exclamation'] > df['num_exclamation'].median()) * 0.1
        )
        
        df['is_fake'] = (fake_score > 0.7).astype(int)
        df['is_fake'] = df['is_fake'] + np.random.binomial(1, 0.05, n_samples)
        df['is_fake'] = df['is_fake'].clip(0, 1)
        
        X = df.drop('is_fake', axis=1)
        y = df['is_fake']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n{'='*60}")
        print(f"DATASET SUMMARY")
        print(f"{'='*60}")
        print(f"Total samples: {len(df)}")
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Features: {list(X.columns)}")
        print(f"Class distribution (train): {pd.Series(y_train).value_counts().to_dict()}")
        print(f"Fake news ratio: {y_train.mean()*100:.2f}%")
        
        return X_train, X_test, y_train, y_test, list(X.columns)
    
    def preprocess_data(self, X_train, X_test, fit=True):
        """
        Preprocess and scale the features.
        
        Args:
            X_train (array): Training features
            X_test (array): Test features
            fit (bool): Whether to fit the scaler
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            X_train_scaled = self.scaler.transform(X_train)
        
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def build_model(self):
        """
        Build the specified ensemble model.
        
        Returns:
            model: Configured model instance
        """
        if self.model_type == 'xgboost':
            model = xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                reg_alpha=0,
                gamma=2.0,
                random_state=self.random_state,
                verbose=0,
                eval_metric='logloss'
            )
            print("✓ XGBoost model built with regularization")
            
        elif self.model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                bootstrap=True,
                oob_score=True,
                random_state=self.random_state,
                n_jobs=-1
            )
            print("✓ Random Forest model built")
            
        elif self.model_type == 'gradient_boosting':
            model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_samples_split=5,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=self.random_state,
                verbose=0
            )
            print("✓ Gradient Boosting model built")
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the fake news detection model.
        
        Args:
            X_train (array): Training features
            y_train (array): Training labels
            X_val (array): Validation features (optional)
            y_val (array): Validation labels (optional)
        """
        print(f"\n{'='*60}")
        print(f"TRAINING {self.model_type.upper()} MODEL")
        print(f"{'='*60}")
        
        # Build and train model
        self.model = self.build_model()
        
        print(f"Training on {len(X_train)} samples...")
        self.model.fit(X_train, y_train, verbose=0)
        
        self.is_trained = True
        
        # Store training history
        self.training_history['timestamp'] = datetime.now().isoformat()
        self.training_history['train_samples'] = len(X_train)
        self.training_history['model_type'] = self.model_type
        
        # Evaluate on training set
        train_pred = self.model.predict(X_train)
        train_proba = self.model.predict_proba(X_train)[:, 1]
        
        train_metrics = {
            'accuracy': accuracy_score(y_train, train_pred),
            'precision': precision_score(y_train, train_pred),
            'recall': recall_score(y_train, train_pred),
            'f1': f1_score(y_train, train_pred),
            'roc_auc': roc_auc_score(y_train, train_proba)
        }
        
        self.training_history['train_metrics'] = train_metrics
        
        print(f"\nTraining Metrics:")
        for metric, value in train_metrics.items():
            print(f"  {metric.upper()}: {value:.4f}")
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_proba = self.model.predict_proba(X_val)[:, 1]
            
            val_metrics = {
                'accuracy': accuracy_score(y_val, val_pred),
                'precision': precision_score(y_val, val_pred),
                'recall': recall_score(y_val, val_pred),
                'f1': f1_score(y_val, val_pred),
                'roc_auc': roc_auc_score(y_val, val_proba)
            }
            
            self.training_history['validation_metrics'] = val_metrics
            
            print(f"\nValidation Metrics:")
            for metric, value in val_metrics.items():
                print(f"  {metric.upper()}: {value:.4f}")
        
        print(f"\n✓ Model training completed successfully!")
    
    def evaluate(self, X_test, y_test, verbose=True):
        """
        Evaluate the trained model on test data.
        
        Args:
            X_test (array): Test features
            y_test (array): Test labels
            verbose (bool): Print detailed results
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"MODEL EVALUATION ON TEST SET")
            print(f"{'='*60}")
        
        # Generate predictions
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        if verbose:
            print(f"\nTest Set Metrics:")
            for metric, value in metrics.items():
                print(f"  {metric.upper()}: {value:.4f}")
            
            print(f"\nConfusion Matrix:")
            print(f"  True Negatives:  {cm[0, 0]}")
            print(f"  False Positives: {cm[0, 1]}")
            print(f"  False Negatives: {cm[1, 0]}")
            print(f"  True Positives:  {cm[1, 1]}")
            
            print(f"\nDetailed Classification Report:")
            print(classification_report(y_test, y_pred, 
                                       target_names=['Real News', 'Fake News']))
        
        metrics['confusion_matrix'] = cm.tolist()
        return metrics
    
    def predict(self, X, return_probability=True):
        """
        Make predictions on new data.
        
        Args:
            X (array): Features for prediction
            return_probability (bool): Return probability scores
            
        Returns:
            array or tuple: Predictions (and probabilities if requested)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.model.predict(X)
        
        if return_probability:
            probabilities = self.model.predict_proba(X)[:, 1]
            return predictions, probabilities
        
        return predictions
    
    def predict_single(self, features_dict):
        """
        Make a prediction for a single news article.
        
        Args:
            features_dict (dict): Dictionary with feature values
            
        Returns:
            dict: Prediction result with confidence
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert to DataFrame and scale
        X = pd.DataFrame([features_dict])
        X_scaled = self.scaler.transform(X)
        
        # Get prediction
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0, 1]
        
        return {
            'prediction': 'FAKE' if prediction == 1 else 'REAL',
            'confidence': float(probability) if prediction == 1 else float(1 - probability),
            'fake_probability': float(probability),
            'real_probability': float(1 - probability)
        }
    
    def get_feature_importance(self, top_n=10):
        """
        Get feature importance from the trained model.
        
        Args:
            top_n (int): Number of top features to return
            
        Returns:
            DataFrame: Feature importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")
        
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError(f"{self.model_type} does not support feature importance")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def save_model(self, filepath):
        """
        Save the trained model and scaler to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_dir = Path(filepath).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = filepath
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save scaler
        scaler_path = model_dir / f"{Path(filepath).stem}_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save metadata
        metadata = {
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'training_history': self.training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        metadata_path = model_dir / f"{Path(filepath).stem}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"✓ Model saved to {model_path}")
        print(f"✓ Scaler saved to {scaler_path}")
        print(f"✓ Metadata saved to {metadata_path}")
    
    def load_model(self, filepath):
        """
        Load a previously trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        model_path = Path(filepath)
        model_dir = model_path.parent
        
        # Load model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load scaler
        scaler_path = model_dir / f"{model_path.stem}_scaler.pkl"
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Load metadata
        metadata_path = model_dir / f"{model_path.stem}_metadata.json"
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.model_type = metadata['model_type']
        self.feature_names = metadata['feature_names']
        self.training_history = metadata['training_history']
        self.is_trained = True
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Model type: {self.model_type}")
        print(f"✓ Features: {len(self.feature_names)}")


def main():
    """
    Main function demonstrating the Fake News Detection Model.
    """
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION MODEL")
    print("="*60)
    
    # Initialize detector
    detector = FakeNewsDetector(model_type='xgboost', random_state=42)
    
    # Generate synthetic dataset
    X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
        n_samples=1000, test_size=0.2, random_state=42
    )
    
    # Store feature names
    detector.feature_names = feature_names
    
    # Preprocess data
    X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
    
    # Train model
    detector.train(X_train_scaled, y_train)
    
    # Evaluate model
    test_metrics = detector.evaluate(X_test_scaled, y_test)
    
    # Get feature importance
    print(f"\n{'='*60}")
    print("TOP 10 MOST IMPORTANT FEATURES")
    print(f"{'='*60}")
    importance_df = detector.get_feature_importance(top_n=10)
    print(importance_df.to_string(index=False))
    
    # Make predictions on new samples
    print(f"\n{'='*60}")
    print("SAMPLE PREDICTIONS")
    print(f"{'='*60}")
    
    sample_indices = [0, 1, 2]
    for idx in sample_indices:
        features_dict = dict(zip(feature_names, X_test.iloc[idx].values))
        result = detector.predict_single(features_dict)
        actual = 'FAKE' if y_test.iloc[idx] == 1 else 'REAL'
        
        print(f"\nSample {idx + 1}:")
        print(f"  Actual: {actual}")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Fake Probability: {result['fake_probability']:.4f}")
    
    # Save model
    model_save_path = "c:/codes/EMFE ELA/fake_news_model.pkl"
    detector.save_model(model_save_path)
    
    # Load and verify
    print(f"\n{'='*60}")
    print("TESTING MODEL PERSISTENCE")
    print(f"{'='*60}")
    
    detector_loaded = FakeNewsDetector()
    detector_loaded.load_model(model_save_path)
    
    # Verify loaded model works
    test_prediction, test_proba = detector_loaded.predict(X_test_scaled[:5])
    print(f"\n✓ Loaded model verified successfully!")
    print(f"  Sample predictions: {test_prediction}")
    print(f"  Fake probability: {test_proba}")
    
    print(f"\n{'='*60}")
    print("✓ FAKE NEWS DETECTION PIPELINE COMPLETED!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
