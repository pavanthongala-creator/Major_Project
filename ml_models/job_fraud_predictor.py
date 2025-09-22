import pandas as pd
import numpy as np
import pickle
import os
from django.conf import settings
from ml_models.models import MLModel, FraudPrediction, JobPosting
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import logging

logger = logging.getLogger(__name__)

class JobFraudPredictor:
    """
    Real-time job fraud prediction using the trained model
    """
    
    def __init__(self):
        self.model = None
        self.tfidf = None
        self.label_encoders = {}
        self.le_employment = None  # For backward compatibility
        self.le_location = None    # For backward compatibility
        self.scaler = None
        self.is_loaded = False
        self.load_model()
    
    def load_model(self):
        """Load the trained model and preprocessors"""
        try:
            model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'trained_models', 'job_fraud_model.pkl')
            
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)
                
                self.model = model_data['model']
                self.tfidf = model_data['tfidf']
                
                # Handle different model formats
                if 'label_encoders' in model_data:
                    # New format with multiple label encoders
                    self.label_encoders = model_data['label_encoders']
                else:
                    # Old format with separate encoders
                    self.le_employment = model_data.get('le_employment')
                    self.le_location = model_data.get('le_location')
                    self.label_encoders = {}
                
                self.scaler = model_data.get('scaler')
                self.accuracy = model_data.get('accuracy', 0.0)
                self.is_loaded = True
                
                logger.info(f"Model loaded successfully. Accuracy: {self.accuracy:.4f}")
            else:
                logger.warning(f"Model file not found at {model_path}")
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.is_loaded = False
    
    def prepare_features(self, job_data):
        """
        Prepare features for a single job posting
        job_data should be a dict with keys: title, description, requirements, etc.
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        # Text features
        text_content = f"{job_data.get('title', '')} {job_data.get('description', '')} {job_data.get('requirements', '')}"
        text_vector = self.tfidf.transform([text_content])
        
        # Prepare categorical features for new model format
        categorical_features = []
        categorical_cols = ['title', 'requirements', 'company_name', 'location', 'employment_type', 
                           'benefits', 'department', 'required_skills', 'education_level', 'industry']
        
        for col in categorical_cols:
            if col in self.label_encoders:
                value = job_data.get(col, 'Unknown')
                try:
                    encoded = self.label_encoders[col].transform([str(value)])[0]
                except ValueError:
                    encoded = 0  # Unknown category
                categorical_features.append(encoded)
            else:
                categorical_features.append(0)  # Default for missing encoders
        
        # Numerical features for new model format
        numerical_features = [
            job_data.get('job_id', 0),
            float(job_data.get('salary_min', 0) or 0),
            float(job_data.get('salary_max', 0) or 0),
            float(job_data.get('experience_level', 0) or 0)
        ]
        
        # Apply scaling if available
        if hasattr(self, 'scaler') and self.scaler is not None:
            numerical_features = self.scaler.transform([numerical_features])
        else:
            numerical_features = np.array([numerical_features])
        
        # Combine features in the order expected by the new model
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([
            csr_matrix(numerical_features),
            csr_matrix([categorical_features]),
            text_vector
        ])
        
        return combined_features
    
    def predict(self, job_data):
        """
        Predict if a job posting is fraudulent
        Returns: (prediction, confidence_score)
        """
        if not self.is_loaded:
            return None, 0.0
        
        try:
            features = self.prepare_features(job_data)
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            probability = self.model.predict_proba(features)[0]
            
            # Get confidence score (probability of the predicted class)
            confidence_score = probability[1] if prediction == 1 else probability[0]
            
            return prediction, confidence_score
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None, 0.0
    
    def predict_job_posting(self, job_posting):
        """
        Predict fraud for a JobPosting model instance
        """
        job_data = {
            'title': job_posting.title,
            'description': job_posting.description,
            'requirements': job_posting.requirements,
            'salary_min': job_posting.salary_min,
            'salary_max': job_posting.salary_max,
            'experience_level': job_posting.experience_level,
            'employment_type': job_posting.employment_type,
            'location': job_posting.location,
            'remote_work': job_posting.remote_work,
        }
        
        prediction, confidence_score = self.predict(job_data)
        
        if prediction is not None:
            # Map prediction to string
            prediction_label = 'fraudulent' if prediction == 1 else 'legitimate'
            
            # Create or update FraudPrediction
            fraud_prediction, created = FraudPrediction.objects.get_or_create(
                job_posting=job_posting,
                defaults={
                    'prediction': prediction_label,
                    'confidence_score': confidence_score,
                    'ml_model': self.get_or_create_ml_model()
                }
            )
            
            if not created:
                # Update existing prediction
                fraud_prediction.prediction = prediction_label
                fraud_prediction.confidence_score = confidence_score
                fraud_prediction.ml_model = self.get_or_create_ml_model()
                fraud_prediction.save()
            
            return fraud_prediction
        
        return None
    
    def get_or_create_ml_model(self):
        """Get or create the ML model record"""
        model_name = "RandomForest Job Fraud Detector"
        model_version = "1.0"
        
        ml_model, created = MLModel.objects.get_or_create(
            name=model_name,
            version=model_version,
            defaults={
                'algorithm': 'RandomForest',
                'accuracy': self.accuracy,
                'is_active': True,
                'description': 'Random Forest classifier for job fraud detection with TF-IDF text features'
            }
        )
        
        return ml_model
    
    def batch_predict(self, job_postings):
        """
        Predict fraud for multiple job postings
        """
        predictions = []
        
        for job_posting in job_postings:
            try:
                prediction = self.predict_job_posting(job_posting)
                predictions.append(prediction)
            except Exception as e:
                logger.error(f"Error predicting for job {job_posting.id}: {e}")
                predictions.append(None)
        
        return predictions

# Global predictor instance
_predictor = None

def get_predictor():
    """Get the global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = JobFraudPredictor()
    return _predictor

def predict_job_fraud(job_posting):
    """
    Convenience function to predict fraud for a job posting
    """
    predictor = get_predictor()
    return predictor.predict_job_posting(job_posting)

def predict_all_unanalyzed_jobs():
    """
    Predict fraud for all job postings that haven't been analyzed
    """
    predictor = get_predictor()
    
    if not predictor.is_loaded:
        logger.warning("Model not loaded, cannot perform predictions")
        return 0
    
    # Get unanalyzed job postings
    unanalyzed_jobs = JobPosting.objects.filter(predictions__isnull=True)
    
    logger.info(f"Found {unanalyzed_jobs.count()} unanalyzed job postings")
    
    predictions = predictor.batch_predict(unanalyzed_jobs)
    successful_predictions = len([p for p in predictions if p is not None])
    
    logger.info(f"Successfully predicted {successful_predictions} job postings")
    
    return successful_predictions