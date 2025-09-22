# ml_models/ml_trainer.py
"""
Machine Learning trainer for job fraud detection
Implements multiple algorithms and model evaluation
"""

import numpy as np
import pandas as pd
import pickle
import joblib
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import os
import logging
from django.conf import settings
from .models import MLModel
from .dataset_manager import JobFraudDatasetManager

logger = logging.getLogger(__name__)

class JobFraudMLTrainer:
    """
    Comprehensive ML trainer for job fraud detection
    """
    
    def __init__(self):
        self.dataset_manager = JobFraudDatasetManager()
        self.models_dir = getattr(settings, 'ML_MODELS_DIR', 'ml_models/trained_models')
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Initialize models
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000
            ),
            'naive_bayes': MultinomialNB(alpha=1.0),
            'neural_network': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                alpha=0.001,
                random_state=42,
                max_iter=500
            )
        }
        
        self.trained_models = {}
        self.model_performance = {}
        self.scaler = StandardScaler()
    
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare training and testing data
        """
        logger.info("Preparing training and testing data...")
        
        # Get dataset
        df = self.dataset_manager.get_latest_dataset()
        
        # Extract features
        X, y = self.dataset_manager.extract_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features for algorithms that need it
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info(f"Training set size: {X_train.shape[0]}")
        logger.info(f"Test set size: {X_test.shape[0]}")
        logger.info(f"Feature dimensions: {X_train.shape[1]}")
        logger.info(f"Fraud rate: {np.mean(y):.2%}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_all_models(self) -> Dict[str, Dict[str, float]]:
        """
        Train all models and evaluate performance
        """
        logger.info("Starting comprehensive model training...")
        
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
                
                # Calculate metrics
                metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                metrics['cv_f1_mean'] = cv_scores.mean()
                metrics['cv_f1_std'] = cv_scores.std()
                
                # Store results
                results[model_name] = metrics
                self.trained_models[model_name] = model
                self.model_performance[model_name] = metrics
                
                # Save model
                self._save_model(model, model_name, metrics)
                
                logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        # Find best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['f1'])
        logger.info(f"Best performing model: {best_model_name} (F1: {results[best_model_name]['f1']:.3f})")
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics
        """
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
    
    def _save_model(self, model: Any, model_name: str, metrics: Dict[str, float]) -> str:
        """
        Save trained model and create database record
        """
        # Save model file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_{timestamp}.pkl"
        filepath = os.path.join(self.models_dir, filename)
        
        joblib.dump(model, filepath)
        
        # Create database record
        try:
            ml_model, created = MLModel.objects.get_or_create(
                name=f"Job Fraud Detector - {model_name.title()}",
                model_type=model_name,
                version=f"v{timestamp}",
                defaults={
                    'file_path': filepath,
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1'],
                    'training_dataset_size': 100,  # Will be updated with actual size
                    'training_date': datetime.now(),
                    'hyperparameters': self._get_model_params(model),
                    'is_active': True
                }
            )
            
            if not created:
                # Update existing model
                ml_model.accuracy = metrics['accuracy']
                ml_model.precision = metrics['precision']
                ml_model.recall = metrics['recall']
                ml_model.f1_score = metrics['f1']
                ml_model.file_path = filepath
                ml_model.training_date = datetime.now()
                ml_model.save()
            
            logger.info(f"Model saved: {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving model to database: {str(e)}")
        
        return filepath
    
    def _get_model_params(self, model: Any) -> Dict[str, Any]:
        """
        Extract model hyperparameters
        """
        try:
            return {k: str(v) for k, v in model.get_params().items()}
        except:
            return {}
    
    def hyperparameter_tuning(self, model_name: str = 'random_forest') -> Dict[str, Any]:
        """
        Perform hyperparameter tuning for specified model
        """
        logger.info(f"Performing hyperparameter tuning for {model_name}...")
        
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        # Define parameter grids
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 150],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7]
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01],
                'kernel': ['rbf', 'linear']
            },
            'logistic_regression': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        if model_name not in param_grids:
            logger.warning(f"No parameter grid defined for {model_name}")
            return {}
        
        # Perform grid search
        base_model = self.models[model_name]
        grid_search = GridSearchCV(
            base_model,
            param_grids[model_name],
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        
        # Evaluate on test set
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else y_pred
        
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Save best model
        self.trained_models[f"{model_name}_tuned"] = best_model
        self._save_model(best_model, f"{model_name}_tuned", metrics)
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_metrics': metrics
        }
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.3f}")
        logger.info(f"Test F1 score: {metrics['f1']:.3f}")
        
        return results
    
    def create_ensemble_model(self) -> Dict[str, float]:
        """
        Create ensemble model combining multiple classifiers
        """
        logger.info("Creating ensemble model...")
        
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        # Train base models if not already trained
        if not self.trained_models:
            self.train_all_models()
        
        # Get predictions from all models
        predictions = []
        for model_name, model in self.trained_models.items():
            if hasattr(model, 'predict_proba'):
                pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                pred_proba = model.predict(X_test)
            predictions.append(pred_proba)
        
        # Average predictions (simple ensemble)
        ensemble_pred_proba = np.mean(predictions, axis=0)
        ensemble_pred = (ensemble_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, ensemble_pred, ensemble_pred_proba)
        
        logger.info(f"Ensemble model - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}")
        
        return metrics
    
    def generate_model_report(self) -> str:
        """
        Generate comprehensive model performance report
        """
        if not self.model_performance:
            logger.warning("No trained models found. Train models first.")
            return ""
        
        report = "Job Fraud Detection - Model Performance Report\n"
        report += "=" * 60 + "\n\n"
        
        # Performance summary
        report += "Model Performance Summary:\n"
        report += "-" * 30 + "\n"
        
        for model_name, metrics in self.model_performance.items():
            report += f"\n{model_name.title()}:\n"
            report += f"  Accuracy:  {metrics['accuracy']:.3f}\n"
            report += f"  Precision: {metrics['precision']:.3f}\n"
            report += f"  Recall:    {metrics['recall']:.3f}\n"
            report += f"  F1 Score:  {metrics['f1']:.3f}\n"
            report += f"  ROC AUC:   {metrics['roc_auc']:.3f}\n"
            report += f"  CV F1:     {metrics.get('cv_f1_mean', 0):.3f} ± {metrics.get('cv_f1_std', 0):.3f}\n"
        
        # Best model recommendation
        best_model = max(self.model_performance.keys(), key=lambda k: self.model_performance[k]['f1'])
        report += f"\nRecommended Model: {best_model.title()}\n"
        report += f"F1 Score: {self.model_performance[best_model]['f1']:.3f}\n"
        
        # Model usage recommendations
        report += "\nUsage Recommendations:\n"
        report += "-" * 25 + "\n"
        report += "- For high precision (fewer false positives): Use model with highest precision\n"
        report += "- For high recall (catching all fraud): Use model with highest recall\n"
        report += "- For balanced performance: Use model with highest F1 score\n"
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        report += f"\nReport generated: {timestamp}\n"
        
        return report
    
    def load_best_model(self) -> Tuple[Any, str]:
        """
        Load the best performing model
        """
        try:
            # Get best model from database
            best_model_record = MLModel.objects.filter(is_active=True).order_by('-f1_score').first()
            
            if best_model_record and os.path.exists(best_model_record.file_path):
                model = joblib.load(best_model_record.file_path)
                logger.info(f"Loaded best model: {best_model_record.name}")
                return model, best_model_record.model_type
            else:
                logger.warning("No suitable model found in database, training new model...")
                self.train_all_models()
                return self.load_best_model()
                
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise