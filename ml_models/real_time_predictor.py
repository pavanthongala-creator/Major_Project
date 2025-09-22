# ml_models/real_time_predictor.py
"""
Real-time fraud prediction system using trained ML models
"""

import numpy as np
import pandas as pd
import joblib
import pickle
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import logging
import os
from django.conf import settings
from .models import JobPosting, FraudPrediction, MLModel
from .dataset_manager import JobFraudDatasetManager
from .ml_trainer import JobFraudMLTrainer

logger = logging.getLogger(__name__)

class RealTimeFraudPredictor:
    """
    Real-time job fraud prediction system
    """
    
    def __init__(self):
        self.dataset_manager = JobFraudDatasetManager()
        self.trainer = JobFraudMLTrainer()
        self.models_dir = getattr(settings, 'ML_MODELS_DIR', 'ml_models/trained_models')
        
        self.loaded_models = {}
        self.model_weights = {}
        self.feature_names = []
        
        # Load models on initialization
        self._load_models()
    
    def _load_models(self):
        """
        Load all available trained models
        """
        try:
            # Get active models from database
            active_models = MLModel.objects.filter(is_active=True).order_by('-f1_score')
            
            if not active_models.exists():
                logger.warning("No trained models found. Training initial models...")
                self.trainer.train_all_models()
                active_models = MLModel.objects.filter(is_active=True).order_by('-f1_score')
            
            for model_record in active_models:
                try:
                    if os.path.exists(model_record.file_path):
                        model = joblib.load(model_record.file_path)
                        self.loaded_models[model_record.model_type] = model
                        
                        # Set weights based on F1 score
                        self.model_weights[model_record.model_type] = model_record.f1_score
                        
                        logger.info(f"Loaded model: {model_record.name} (F1: {model_record.f1_score:.3f})")
                    else:
                        logger.warning(f"Model file not found: {model_record.file_path}")
                
                except Exception as e:
                    logger.error(f"Error loading model {model_record.name}: {str(e)}")
            
            if not self.loaded_models:
                raise Exception("No models could be loaded")
                
            logger.info(f"Successfully loaded {len(self.loaded_models)} models")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise
    
    def predict_fraud(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict fraud probability for a job posting
        
        Args:
            job_data: Dictionary containing job posting information
            
        Returns:
            Dictionary with prediction results
        """
        start_time = datetime.now()
        
        try:
            # Prepare job data
            df = pd.DataFrame([job_data])
            
            # Extract features using the same pipeline as training
            X, _ = self.dataset_manager.extract_features(df)
            
            # Scale features
            X_scaled = self.trainer.scaler.transform(X)
            
            # Get predictions from all models
            predictions = {}
            probabilities = {}
            
            for model_name, model in self.loaded_models.items():
                try:
                    # Get prediction
                    pred = model.predict(X_scaled)[0]
                    predictions[model_name] = pred
                    
                    # Get probability if available
                    if hasattr(model, 'predict_proba'):
                        prob = model.predict_proba(X_scaled)[0][1]  # Probability of fraud class
                    else:
                        prob = float(pred)
                    
                    probabilities[model_name] = prob
                    
                except Exception as e:
                    logger.warning(f"Error with model {model_name}: {str(e)}")
                    continue
            
            # Ensemble prediction (weighted average)
            ensemble_probability = self._calculate_ensemble_prediction(probabilities)
            ensemble_prediction = 1 if ensemble_probability > 0.5 else 0
            
            # Determine confidence and risk level
            confidence_score = ensemble_probability if ensemble_prediction == 1 else (1 - ensemble_probability)
            risk_level = self._determine_risk_level(ensemble_probability)
            prediction_label = self._get_prediction_label(ensemble_prediction, ensemble_probability)
            
            # Get explanation
            explanation = self._generate_explanation(job_data, ensemble_probability, predictions)
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            result = {
                'is_fraudulent': bool(ensemble_prediction),
                'fraud_probability': float(ensemble_probability),
                'confidence_score': float(confidence_score),
                'prediction_label': prediction_label,
                'risk_level': risk_level,
                'model_predictions': predictions,
                'model_probabilities': probabilities,
                'explanation': explanation,
                'processing_time': processing_time,
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Prediction completed in {processing_time:.3f}s - Fraud: {ensemble_prediction} ({ensemble_probability:.3f})")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise
    
    def _calculate_ensemble_prediction(self, probabilities: Dict[str, float]) -> float:
        """
        Calculate weighted ensemble prediction
        """
        if not probabilities:
            return 0.0
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for model_name, prob in probabilities.items():
            weight = self.model_weights.get(model_name, 1.0)
            weighted_sum += prob * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _determine_risk_level(self, probability: float) -> str:
        """
        Determine risk level based on probability
        """
        if probability >= 0.8:
            return 'high'
        elif probability >= 0.6:
            return 'medium'
        elif probability >= 0.3:
            return 'low'
        else:
            return 'very_low'
    
    def _get_prediction_label(self, prediction: int, probability: float) -> str:
        """
        Get human-readable prediction label
        """
        if prediction == 1:
            if probability >= 0.8:
                return 'fraudulent'
            else:
                return 'suspicious'
        else:
            return 'legitimate'
    
    def _generate_explanation(self, job_data: Dict[str, Any], probability: float, predictions: Dict[str, int]) -> Dict[str, Any]:
        """
        Generate explanation for the prediction
        """
        explanation = {
            'summary': '',
            'risk_factors': [],
            'positive_indicators': [],
            'model_consensus': '',
            'recommendation': ''
        }
        
        # Analyze job data for risk factors
        risk_factors = []
        positive_indicators = []
        
        # Check salary
        salary_min = job_data.get('salary_min', 0) or 0
        salary_max = job_data.get('salary_max', 0) or 0
        
        if salary_min > 200000 or salary_max > 300000:
            risk_factors.append("Unusually high salary offer")
        elif salary_min > 0 and salary_max > 0:
            positive_indicators.append("Realistic salary range provided")
        
        # Check description length and quality
        description = job_data.get('description', '')
        if len(description) < 100:
            risk_factors.append("Very short job description")
        elif len(description) > 500:
            positive_indicators.append("Detailed job description")
        
        # Check for contact information
        if not job_data.get('contact_email') and not job_data.get('contact_phone'):
            risk_factors.append("No contact information provided")
        else:
            positive_indicators.append("Contact information available")
        
        # Check for urgent language
        urgent_keywords = ['urgent', 'immediate', 'asap', 'hurry', 'limited time', 'act now']
        if any(keyword in description.lower() for keyword in urgent_keywords):
            risk_factors.append("Contains urgent/pressure language")
        
        # Check for money-related red flags
        money_keywords = ['pay fee', 'registration fee', 'processing fee', 'easy money', 'guaranteed income']
        if any(keyword in description.lower() for keyword in money_keywords):
            risk_factors.append("Contains money-related red flags")
        
        explanation['risk_factors'] = risk_factors
        explanation['positive_indicators'] = positive_indicators
        
        # Model consensus analysis
        fraud_predictions = sum(predictions.values())
        total_models = len(predictions)
        
        if fraud_predictions == total_models:
            explanation['model_consensus'] = "All models agree this is fraudulent"
        elif fraud_predictions == 0:
            explanation['model_consensus'] = "All models agree this is legitimate"
        else:
            explanation['model_consensus'] = f"{fraud_predictions}/{total_models} models detected fraud"
        
        # Generate summary
        if probability >= 0.8:
            explanation['summary'] = "High risk of fraud detected. Multiple red flags identified."
            explanation['recommendation'] = "Strongly recommend avoiding this job posting."
        elif probability >= 0.6:
            explanation['summary'] = "Moderate fraud risk. Some suspicious elements detected."
            explanation['recommendation'] = "Exercise caution and verify details before proceeding."
        elif probability >= 0.3:
            explanation['summary'] = "Low fraud risk. Minor concerns identified."
            explanation['recommendation'] = "Generally safe, but verify key details."
        else:
            explanation['summary'] = "Very low fraud risk. Job posting appears legitimate."
            explanation['recommendation'] = "Safe to proceed with application."
        
        return explanation
    
    def batch_predict(self, job_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Predict fraud for multiple job postings
        """
        logger.info(f"Starting batch prediction for {len(job_data_list)} jobs")
        
        results = []
        
        for i, job_data in enumerate(job_data_list):
            try:
                result = self.predict_fraud(job_data)
                result['batch_index'] = i
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error predicting job {i}: {str(e)}")
                results.append({
                    'batch_index': i,
                    'error': str(e),
                    'is_fraudulent': False,
                    'fraud_probability': 0.0,
                    'confidence_score': 0.0
                })
        
        logger.info(f"Batch prediction completed. {len(results)} results generated.")
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models
        """
        model_info = {
            'loaded_models': list(self.loaded_models.keys()),
            'model_weights': self.model_weights,
            'total_models': len(self.loaded_models),
            'ensemble_method': 'weighted_average'
        }
        
        # Get model details from database
        model_details = {}
        for model_type in self.loaded_models.keys():
            try:
                model_record = MLModel.objects.filter(
                    model_type=model_type, 
                    is_active=True
                ).order_by('-created_at').first()
                
                if model_record:
                    model_details[model_type] = {
                        'name': model_record.name,
                        'version': model_record.version,
                        'accuracy': model_record.accuracy,
                        'precision': model_record.precision,
                        'recall': model_record.recall,
                        'f1_score': model_record.f1_score,
                        'training_date': model_record.training_date.isoformat() if model_record.training_date else None
                    }
            except Exception as e:
                logger.warning(f"Could not get details for model {model_type}: {str(e)}")
        
        model_info['model_details'] = model_details
        
        return model_info
    
    def retrain_models(self) -> Dict[str, Any]:
        """
        Retrain models with latest data
        """
        logger.info("Starting model retraining...")
        
        try:
            # Collect latest data
            df = self.dataset_manager.collect_training_data()
            
            if len(df) < 10:
                logger.warning("Insufficient data for retraining. Need at least 10 samples.")
                return {'status': 'insufficient_data', 'samples': len(df)}
            
            # Save updated dataset
            self.dataset_manager.save_dataset(df)
            
            # Retrain models
            results = self.trainer.train_all_models()
            
            # Reload models
            self._load_models()
            
            logger.info("Model retraining completed successfully")
            
            return {
                'status': 'success',
                'training_samples': len(df),
                'model_results': results,
                'retrained_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error during model retraining: {str(e)}")
            return {'status': 'error', 'error': str(e)}

# Global predictor instance
predictor = None

def get_predictor() -> RealTimeFraudPredictor:
    """
    Get global predictor instance (singleton pattern)
    """
    global predictor
    if predictor is None:
        predictor = RealTimeFraudPredictor()
    return predictor