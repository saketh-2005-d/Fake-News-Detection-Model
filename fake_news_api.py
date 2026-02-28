"""
Fake News Detector - REST API for Deployment

A Flask-based REST API for serving fake news predictions in production.

Usage:
    python fake_news_api.py
    
Then make requests to:
    POST http://localhost:5000/predict
    {
        "title_length": 120,
        "num_punctuation": 15,
        "num_uppercase": 45,
        ...
    }
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from fake_news_detector import FakeNewsDetector
import logging
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global detector instance
detector = None
model_loaded = False

# Expected features
REQUIRED_FEATURES = [
    'title_length', 'num_punctuation', 'num_uppercase', 'num_exclamation',
    'avg_word_length', 'sentiment_score', 'claim_density',
    'source_credibility', 'sharing_velocity', 'engagement_rate'
]


def load_detector():
    """Load or train the detector model"""
    global detector, model_loaded
    
    try:
        detector = FakeNewsDetector(model_type='xgboost')
        
        model_path = "fake_news_model.pkl"
        
        if os.path.exists(model_path):
            logger.info("Loading pre-trained model...")
            detector.load_model(model_path)
            model_loaded = True
            logger.info("Pre-trained model loaded successfully")
        else:
            logger.info("Pre-trained model not found. Training new model...")
            X_train, X_test, y_train, y_test, feature_names = detector.generate_synthetic_data(
                n_samples=1000, test_size=0.2
            )
            detector.feature_names = feature_names
            
            X_train_scaled, X_test_scaled = detector.preprocess_data(X_train, X_test, fit=True)
            detector.train(X_train_scaled, y_train)
            
            # Save model
            detector.save_model(model_path)
            model_loaded = True
            logger.info("New model trained and saved")
            
    except Exception as e:
        logger.error(f"Error loading detector: {str(e)}")
        raise


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model_loaded
    }), 200


@app.route('/info', methods=['GET'])
def model_info():
    """Get model information"""
    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': detector.model_type,
        'features': detector.feature_names,
        'training_info': detector.training_history,
        'timestamp': datetime.now().isoformat()
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a prediction for a single article.
    
    Request body (JSON):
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
    
    Response:
    {
        "prediction": "FAKE",
        "confidence": 0.92,
        "fake_probability": 0.92,
        "real_probability": 0.08,
        "timestamp": "2024-01-15T10:30:45.123456"
    }
    """
    
    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        # Validate required features
        missing_features = [f for f in REQUIRED_FEATURES if f not in data]
        if missing_features:
            return jsonify({
                'error': 'Missing required features',
                'missing': missing_features
            }), 400
        
        # Create features dictionary with only required features
        features_dict = {f: data[f] for f in REQUIRED_FEATURES}
        
        # Make prediction
        result = detector.predict_single(features_dict)
        
        # Add metadata
        result['timestamp'] = datetime.now().isoformat()
        result['required_features'] = REQUIRED_FEATURES
        
        return jsonify(result), 200
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({'error': f'Validation error: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """
    Make predictions for multiple articles.
    
    Request body (JSON):
    {
        "articles": [
            {article1_features},
            {article2_features},
            ...
        ]
    }
    """
    
    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'articles' not in data:
            return jsonify({'error': 'No articles provided'}), 400
        
        articles = data['articles']
        if not isinstance(articles, list):
            return jsonify({'error': 'Articles must be a list'}), 400
        
        # Make predictions
        predictions = []
        errors = []
        
        for idx, article in enumerate(articles):
            try:
                # Validate features
                missing_features = [f for f in REQUIRED_FEATURES if f not in article]
                if missing_features:
                    errors.append({
                        'article_index': idx,
                        'error': 'Missing features',
                        'missing': missing_features
                    })
                    continue
                
                # Create features dict
                features_dict = {f: article[f] for f in REQUIRED_FEATURES}
                
                # Make prediction
                result = detector.predict_single(features_dict)
                result['article_index'] = idx
                predictions.append(result)
                
            except Exception as e:
                errors.append({
                    'article_index': idx,
                    'error': str(e)
                })
        
        return jsonify({
            'successful_predictions': len(predictions),
            'failed_predictions': len(errors),
            'predictions': predictions,
            'errors': errors if errors else None,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': f'Batch prediction error: {str(e)}'}), 500


@app.route('/features', methods=['GET'])
def get_features():
    """Get list of required features"""
    return jsonify({
        'required_features': REQUIRED_FEATURES,
        'count': len(REQUIRED_FEATURES),
        'timestamp': datetime.now().isoformat()
    }), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': [
            'GET /health',
            'GET /info',
            'GET /features',
            'POST /predict',
            'POST /predict_batch'
        ]
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("\n" + "="*70)
    print("FAKE NEWS DETECTION - REST API")
    print("="*70)
    
    # Load model
    print("\nInitializing detector...")
    load_detector()
    
    print("\n" + "="*70)
    print("API ENDPOINTS:")
    print("="*70)
    print("GET  /health           - Health check")
    print("GET  /info             - Model information")
    print("GET  /features         - List required features")
    print("POST /predict          - Predict single article")
    print("POST /predict_batch    - Predict multiple articles")
    print("="*70)
    print("\nStarting server at http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,  # Set to True for development
        use_reloader=False
    )
