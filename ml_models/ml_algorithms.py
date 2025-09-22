# ml_models/ml_algorithms.py
"""
Implementation of multiple ML algorithms for job posting fraud detection
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, 
    StratifiedKFold, validation_curve
)
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, accuracy_score,
    precision_score, recall_score
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class MLModelManager:
    """
    Comprehensive ML model manager for fraud detection
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.model_configs = {}
        self.training_history = {}
        self.evaluation_results = {}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        
        # Initialize model configurations
        self._initialize_model_configs()
    
    def _initialize_model_configs(self):
        """Initialize default configurations for each model"""
        self.model_configs = {
            'random_forest': {
                'model_class': RandomForestClassifier,
                'default_params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2,
                    'random_state': self.random_state,
                    'n_jobs': -1
                },
                'param_grid': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                },
                'target_accuracy': 0.87  # 85-90% target
            },
            'svm': {
                'model_class': SVC,
                'default_params': {
                    'kernel': 'rbf',
                    'C': 1.0,
                    'gamma': 'scale',
                    'probability': True,
                    'random_state': self.random_state
                },
                'param_grid': {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                    'kernel': ['rbf', 'linear', 'poly']
                },
                'target_accuracy': 0.825  # 80-85% target
            },
            'logistic_regression': {
                'model_class': LogisticRegression,
                'default_params': {
                    'C': 1.0,
                    'penalty': 'l2',
                    'solver': 'lbfgs',
                    'max_iter': 1000,
                    'random_state': self.random_state
                },
                'param_grid': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2', 'elasticnet'],
                    'solver': ['liblinear', 'lbfgs', 'saga']
                },
                'target_accuracy': 0.775  # 75-80% target
            },
            'naive_bayes': {
                'model_class': GaussianNB,
                'default_params': {
                    'var_smoothing': 1e-9
                },
                'param_grid': {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
                },
                'target_accuracy': 0.725  # 70-75% target
            }
        }
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, 
                    test_size: float = 0.2, scale_features: bool = True) -> Dict:
        """Prepare data for training and testing"""
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y, test_size=test_size, 
            random_state=self.random_state, stratify=y
        )
        
        # Scale features if requested
        if scale_features:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
            X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   use_grid_search: bool = True, cv_folds: int = 5) -> Dict:
        """Train a specific model with optional hyperparameter tuning"""
        if model_name not in self.model_configs:
            raise ValueError(f"Model {model_name} not supported")
        
        config = self.model_configs[model_name]
        
        print(f"Training {model_name}...")
        start_time = datetime.now()
        
        if use_grid_search:
            # Hyperparameter tuning with GridSearchCV
            base_model = config['model_class'](**config['default_params'])
            
            # Use stratified k-fold for imbalanced datasets
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
            
            grid_search = GridSearchCV(
                base_model,
                config['param_grid'],
                cv=cv,
                scoring='f1',  # Use F1 score for imbalanced datasets
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            
            # Store grid search results
            tuning_results = {
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
        else:
            # Train with default parameters
            best_model = config['model_class'](**config['default_params'])
            best_model.fit(X_train, y_train)
            tuning_results = None
        
        # Calibrate model for better probability estimates
        calibrated_model = CalibratedClassifierCV(best_model, method='sigmoid', cv=3)
        calibrated_model.fit(X_train, y_train)
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Store model and training info
        self.models[model_name] = {
            'model': calibrated_model,
            'base_model': best_model,
            'training_time': training_time,
            'feature_names': X_train.columns.tolist()
        }
        
        # Store training history
        self.training_history[model_name] = {
            'timestamp': datetime.now().isoformat(),
            'training_samples': len(X_train),
            'features_count': X_train.shape[1],
            'tuning_results': tuning_results,
            'training_time_seconds': training_time
        }
        
        print(f"{model_name} training completed in {training_time:.2f} seconds")
        
        return {
            'model': calibrated_model,
            'training_time': training_time,
            'tuning_results': tuning_results
        }
    
    def evaluate_model(self, model_name: str, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Comprehensive model evaluation"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.models[model_name]['model']
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
        
        # Precision-Recall curve data
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
        
        # Feature importance (if available)
        feature_importance = self._get_feature_importance(model_name)
        
        # Evaluation results
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'roc_curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            },
            'precision_recall_curve': {
                'precision': precision_curve.tolist(),
                'recall': recall_curve.tolist(),
                'thresholds': pr_thresholds.tolist()
            },
            'feature_importance': feature_importance,
            'target_met': accuracy >= self.model_configs[model_name]['target_accuracy']
        }
        
        # Store evaluation results
        self.evaluation_results[model_name] = results
        
        print(f"{model_name} Evaluation Results:")
        print(f"Accuracy: {accuracy:.4f} (Target: {self.model_configs[model_name]['target_accuracy']:.3f})")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Target Met: {'✅' if results['target_met'] else '❌'}")
        print("-" * 50)
        
        return results
    
    def _get_feature_importance(self, model_name: str) -> Optional[Dict]:
        """Extract feature importance from model if available"""
        if model_name not in self.models:
            return None
        
        base_model = self.models[model_name]['base_model']
        feature_names = self.models[model_name]['feature_names']
        
        if hasattr(base_model, 'feature_importances_'):
            # Tree-based models (Random Forest)
            importance_scores = base_model.feature_importances_
            feature_importance = dict(zip(feature_names, importance_scores))
            
            # Sort by importance
            sorted_importance = dict(sorted(feature_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
            
            self.feature_importance[model_name] = sorted_importance
            return sorted_importance
        
        elif hasattr(base_model, 'coef_'):
            # Linear models (Logistic Regression, SVM)
            if len(base_model.coef_.shape) == 1:
                importance_scores = np.abs(base_model.coef_)
            else:
                importance_scores = np.abs(base_model.coef_[0])
            
            feature_importance = dict(zip(feature_names, importance_scores))
            sorted_importance = dict(sorted(feature_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
            
            self.feature_importance[model_name] = sorted_importance
            return sorted_importance
        
        return None
    
    def train_all_models(self, X: pd.DataFrame, y: pd.Series, 
                        test_size: float = 0.2, use_grid_search: bool = True) -> Dict:
        """Train all models and evaluate them"""
        print("Starting comprehensive model training...")
        print(f"Dataset shape: {X.shape}")
        print(f"Class distribution: {y.value_counts().to_dict()}")
        print("=" * 60)
        
        # Prepare data
        data_splits = self.prepare_data(X, y, test_size=test_size)
        
        all_results = {}
        
        # Train each model
        for model_name in self.model_configs.keys():
            try:
                # Training
                training_result = self.train_model(
                    model_name, 
                    data_splits['X_train'], 
                    data_splits['y_train'],
                    use_grid_search=use_grid_search
                )
                
                # Evaluation
                evaluation_result = self.evaluate_model(
                    model_name,
                    data_splits['X_test'],
                    data_splits['y_test']
                )
                
                all_results[model_name] = {
                    'training': training_result,
                    'evaluation': evaluation_result
                }
                
            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
                all_results[model_name] = {'error': str(e)}
        
        return all_results
    
    def predict(self, model_name: str, X: pd.DataFrame, 
               return_probabilities: bool = True) -> Dict:
        """Make predictions using a trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.models[model_name]['model']
        
        # Ensure features match training data
        expected_features = self.models[model_name]['feature_names']
        X_aligned = X.reindex(columns=expected_features, fill_value=0)
        
        # Predictions
        predictions = model.predict(X_aligned)
        
        result = {
            'predictions': predictions.tolist(),
            'model_name': model_name
        }
        
        if return_probabilities:
            probabilities = model.predict_proba(X_aligned)
            result['probabilities'] = probabilities.tolist()
            result['fraud_probability'] = probabilities[:, 1].tolist()
        
        return result
    
    def get_model_comparison(self) -> pd.DataFrame:
        """Create a comparison table of all models"""
        if not self.evaluation_results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, results in self.evaluation_results.items():
            if 'error' not in results:
                comparison_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Accuracy': results['accuracy'],
                    'Precision': results['precision'],
                    'Recall': results['recall'],
                    'F1 Score': results['f1_score'],
                    'ROC AUC': results['roc_auc'],
                    'Target Met': '✅' if results['target_met'] else '❌',
                    'Target Accuracy': self.model_configs[model_name]['target_accuracy']
                })
        
        df = pd.DataFrame(comparison_data)
        
        if not df.empty:
            # Sort by F1 score (best for imbalanced datasets)
            df = df.sort_values('F1 Score', ascending=False)
        
        return df
    
    def plot_model_comparison(self, save_path: Optional[str] = None):
        """Plot model comparison charts"""
        if not self.evaluation_results:
            print("No evaluation results to plot")
            return
        
        # Prepare data for plotting
        models = []
        metrics = []
        values = []
        
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        for model_name, results in self.evaluation_results.items():
            if 'error' not in results:
                for metric in metric_names:
                    models.append(model_name.replace('_', ' ').title())
                    metrics.append(metric.replace('_', ' ').title())
                    values.append(results[metric])
        
        # Create DataFrame for plotting
        plot_df = pd.DataFrame({
            'Model': models,
            'Metric': metrics,
            'Value': values
        })
        
        # Create comparison plot
        plt.figure(figsize=(12, 8))
        
        # Bar plot
        plt.subplot(2, 2, 1)
        comparison_df = self.get_model_comparison()
        if not comparison_df.empty:
            metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
            x = np.arange(len(comparison_df))
            width = 0.15
            
            for i, metric in enumerate(metrics_to_plot):
                plt.bar(x + i * width, comparison_df[metric], width, label=metric)
            
            plt.xlabel('Models')
            plt.ylabel('Score')
            plt.title('Model Performance Comparison')
            plt.xticks(x + width * 2, comparison_df['Model'], rotation=45)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # ROC curves
        plt.subplot(2, 2, 2)
        for model_name, results in self.evaluation_results.items():
            if 'error' not in results:
                roc_data = results['roc_curve']
                plt.plot(roc_data['fpr'], roc_data['tpr'], 
                        label=f"{model_name.replace('_', ' ').title()} (AUC: {results['roc_auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Precision-Recall curves
        plt.subplot(2, 2, 3)
        for model_name, results in self.evaluation_results.items():
            if 'error' not in results:
                pr_data = results['precision_recall_curve']
                plt.plot(pr_data['recall'], pr_data['precision'],
                        label=f"{model_name.replace('_', ' ').title()}")
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Feature importance for Random Forest
        plt.subplot(2, 2, 4)
        if 'random_forest' in self.feature_importance:
            importance_data = self.feature_importance['random_forest']
            top_features = dict(list(importance_data.items())[:10])  # Top 10 features
            
            features = list(top_features.keys())
            importances = list(top_features.values())
            
            plt.barh(features, importances)
            plt.xlabel('Feature Importance')
            plt.title('Top 10 Features (Random Forest)')
            plt.gca().invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plots saved to {save_path}")
        
        plt.show()
    
    def save_models(self, save_directory: str):
        """Save all trained models to disk"""
        import os
        os.makedirs(save_directory, exist_ok=True)
        
        for model_name, model_data in self.models.items():
            model_path = os.path.join(save_directory, f"{model_name}_model.joblib")
            joblib.dump(model_data['model'], model_path)
            
            # Save model metadata
            metadata = {
                'model_name': model_name,
                'training_time': model_data['training_time'],
                'feature_names': model_data['feature_names'],
                'training_history': self.training_history.get(model_name, {}),
                'evaluation_results': self.evaluation_results.get(model_name, {})
            }
            
            metadata_path = os.path.join(save_directory, f"{model_name}_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
        
        # Save scaler
        scaler_path = os.path.join(save_directory, "scaler.joblib")
        joblib.dump(self.scaler, scaler_path)
        
        print(f"All models saved to {save_directory}")
    
    def load_models(self, load_directory: str):
        """Load trained models from disk"""
        import os
        
        model_files = [f for f in os.listdir(load_directory) if f.endswith('_model.joblib')]
        
        for model_file in model_files:
            model_name = model_file.replace('_model.joblib', '')
            model_path = os.path.join(load_directory, model_file)
            
            # Load model
            model = joblib.load(model_path)
            
            # Load metadata
            metadata_path = os.path.join(load_directory, f"{model_name}_metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                self.models[model_name] = {
                    'model': model,
                    'training_time': metadata.get('training_time', 0),
                    'feature_names': metadata.get('feature_names', [])
                }
                
                self.training_history[model_name] = metadata.get('training_history', {})
                self.evaluation_results[model_name] = metadata.get('evaluation_results', {})
        
        # Load scaler
        scaler_path = os.path.join(load_directory, "scaler.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        
        print(f"Loaded {len(self.models)} models from {load_directory}")
    
    def get_prediction_explanation(self, model_name: str, X: pd.DataFrame, 
                                 index: int = 0) -> Dict:
        """Get explanation for a specific prediction"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        # Get prediction
        prediction_result = self.predict(model_name, X.iloc[[index]])
        prediction = prediction_result['predictions'][0]
        fraud_prob = prediction_result['fraud_probability'][0]
        
        # Get feature contributions (simplified)
        feature_names = self.models[model_name]['feature_names']
        feature_values = X.iloc[index].reindex(feature_names, fill_value=0)
        
        # Get feature importance
        feature_importance = self.feature_importance.get(model_name, {})
        
        # Create explanation
        explanation = {
            'prediction': prediction,
            'fraud_probability': fraud_prob,
            'confidence': 'High' if abs(fraud_prob - 0.5) > 0.3 else 'Medium' if abs(fraud_prob - 0.5) > 0.1 else 'Low',
            'key_factors': []
        }
        
        # Top contributing features
        if feature_importance:
            top_features = list(feature_importance.keys())[:5]
            
            for feature in top_features:
                if feature in feature_values.index:
                    feature_value = feature_values[feature]
                    importance = feature_importance[feature]
                    
                    explanation['key_factors'].append({
                        'feature': feature,
                        'value': feature_value,
                        'importance': importance,
                        'interpretation': self._interpret_feature(feature, feature_value)
                    })
        
        return explanation
    
    def _interpret_feature(self, feature_name: str, value: float) -> str:
        """Provide human-readable interpretation of feature values"""
        # This is a simplified interpretation - in practice, you'd have more sophisticated logic
        
        if 'fraud_score' in feature_name.lower():
            if value > 0.7:
                return "High fraud indicators detected"
            elif value > 0.3:
                return "Moderate fraud indicators"
            else:
                return "Low fraud indicators"
        
        elif 'salary' in feature_name.lower():
            if value > 150000:
                return "Above average salary range"
            elif value < 30000:
                return "Below average salary range"
            else:
                return "Normal salary range"
        
        elif 'word_count' in feature_name.lower():
            if value > 500:
                return "Detailed description"
            elif value < 50:
                return "Very brief description"
            else:
                return "Standard description length"
        
        elif 'email' in feature_name.lower() and 'personal' in feature_name.lower():
            return "Personal email domain used" if value > 0 else "Professional email domain"
        
        else:
            return f"Value: {value:.3f}"


# Example usage and testing
if __name__ == "__main__":
    # Create sample dataset
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic features
    sample_data = {
        'title_word_count': np.random.randint(2, 10, n_samples),
        'description_word_count': np.random.randint(50, 500, n_samples),
        'salary_min': np.random.randint(30000, 150000, n_samples),
        'fraud_score': np.random.random(n_samples),
        'company_name_length': np.random.randint(5, 30, n_samples),
        'email_personal': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'description_complexity': np.random.random(n_samples),
    }
    
    # Create target variable (fraudulent = 1, legitimate = 0)
    # Make it somewhat realistic by correlating with features
    fraud_probability = (
        0.3 * sample_data['fraud_score'] +
        0.2 * sample_data['email_personal'] +
        0.1 * (sample_data['salary_min'] > 120000) +
        0.2 * (sample_data['description_word_count'] < 100) +
        0.1 * np.random.random(n_samples)
    )
    
    fraudulent = (fraud_probability > 0.4).astype(int)
    
    # Create DataFrame
    X = pd.DataFrame(sample_data)
    y = pd.Series(fraudulent, name='fraudulent')
    
    print(f"Dataset created: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    # Initialize and train models
    ml_manager = MLModelManager()
    
    # Train all models
    results = ml_manager.train_all_models(X, y, use_grid_search=False)  # Set to False for quick testing
    
    # Show comparison
    comparison_df = ml_manager.get_model_comparison()
    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))
    
    # Plot results (commented out for testing without display)
    # ml_manager.plot_model_comparison()
    
    # Test prediction
    sample_prediction = ml_manager.predict('random_forest', X.head(1))
    print(f"\nSample prediction: {sample_prediction}")
    
    # Test explanation
    explanation = ml_manager.get_prediction_explanation('random_forest', X, index=0)
    print(f"\nPrediction explanation: {explanation}")