#!/usr/bin/env python
"""
Advanced ML Training System for JobGuard Pro
============================================

This script uses the existing dataset to train multiple ML models with improved accuracy
through advanced feature engineering, hyperparameter tuning, and ensemble methods.
"""

import pandas as pd
import numpy as np
import json
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
import joblib


class AdvancedJobFraudTrainer:
    """Advanced ML training system with improved feature engineering and model optimization"""
    
    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path or "ml_models/datasets/job_fraud_dataset_20250922_130011.csv"
        self.models = {}
        self.vectorizers = {}
        self.scalers = {}
        self.feature_names = []
        self.best_model = None
        
    def load_and_prepare_data(self):
        """Load and prepare the dataset with advanced preprocessing"""
        
        print("📊 Loading dataset...")
        df = pd.read_csv(self.dataset_path)
        
        print(f"Dataset loaded: {len(df)} samples")
        print(f"Fraud distribution: {df['is_fraudulent'].value_counts().to_dict()}")
        print(f"Fraud rate: {df['is_fraudulent'].mean():.1%}")
        
        # Clean and preprocess data
        df = self._clean_data(df)
        
        return df
    
    def _clean_data(self, df):
        """Clean and preprocess the dataset"""
        
        # Fill missing values
        text_columns = ['title', 'description', 'requirements', 'benefits', 'company_name', 'location']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('').astype(str)
        
        # Clean numerical columns
        numerical_columns = ['salary_min', 'salary_max']
        for col in numerical_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Parse fraud indicators if available
        if 'fraud_indicators' in df.columns:
            df['fraud_indicators_parsed'] = df['fraud_indicators'].apply(self._parse_fraud_indicators)
        
        print("✅ Data cleaned and preprocessed")
        return df
    
    def _parse_fraud_indicators(self, indicators_str):
        """Parse fraud indicators from string format"""
        try:
            if pd.isna(indicators_str) or indicators_str == '':
                return []
            # Try to parse as JSON-like list
            indicators = eval(indicators_str) if isinstance(indicators_str, str) else indicators_str
            return indicators if isinstance(indicators, list) else []
        except:
            return []
    
    def extract_advanced_features(self, df):
        """Extract advanced features for better ML performance"""
        
        print("🔧 Extracting advanced features...")
        
        # Combine text fields
        df['combined_text'] = (
            df['title'].fillna('') + ' ' + 
            df['description'].fillna('') + ' ' + 
            df['requirements'].fillna('') + ' ' +
            df['benefits'].fillna('')
        )
        
        # Advanced text features using multiple vectorizers
        print("   📝 Creating text features...")
        
        # TF-IDF features (word-level)
        self.vectorizers['tfidf_word'] = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            lowercase=True,
            min_df=2,
            max_df=0.8
        )
        
        # TF-IDF features (character-level for capturing patterns)
        self.vectorizers['tfidf_char'] = TfidfVectorizer(
            max_features=500,
            analyzer='char',
            ngram_range=(2, 4),
            lowercase=True,
            min_df=2
        )
        
        # Count vectorizer for specific fraud keywords
        fraud_keywords = [
            'urgent', 'guaranteed', 'easy money', 'work from home', 'make money',
            'no experience', 'limited time', 'act now', 'free', 'bonus',
            'opportunity', 'amazing', 'incredible', 'unbelievable'
        ]
        
        self.vectorizers['keywords'] = CountVectorizer(
            vocabulary=fraud_keywords,
            binary=True,
            lowercase=True
        )
        
        # Extract text features
        tfidf_word_features = self.vectorizers['tfidf_word'].fit_transform(df['combined_text']).toarray()
        tfidf_char_features = self.vectorizers['tfidf_char'].fit_transform(df['combined_text']).toarray()
        keyword_features = self.vectorizers['keywords'].fit_transform(df['combined_text']).toarray()
        
        print(f"   - TF-IDF word features: {tfidf_word_features.shape[1]}")
        print(f"   - TF-IDF char features: {tfidf_char_features.shape[1]}")
        print(f"   - Keyword features: {keyword_features.shape[1]}")
        
        # Advanced numerical features
        print("   🔢 Creating numerical features...")
        numerical_features = []
        
        for _, row in df.iterrows():
            features = self._extract_numerical_features(row)
            numerical_features.append(features)
        
        numerical_features = np.array(numerical_features)
        
        # Scale numerical features
        self.scalers['numerical'] = RobustScaler()
        numerical_features_scaled = self.scalers['numerical'].fit_transform(numerical_features)
        
        print(f"   - Numerical features: {numerical_features_scaled.shape[1]}")
        
        # Combine all features
        X = np.hstack([
            tfidf_word_features,
            tfidf_char_features, 
            keyword_features,
            numerical_features_scaled
        ])
        
        y = df['is_fraudulent'].values
        
        # Store feature names for later interpretation
        self.feature_names = (
            list(self.vectorizers['tfidf_word'].get_feature_names_out()) +
            list(self.vectorizers['tfidf_char'].get_feature_names_out()) +
            list(self.vectorizers['keywords'].get_feature_names_out()) +
            self._get_numerical_feature_names()
        )
        
        print(f"✅ Total features extracted: {X.shape[1]}")
        print(f"   Target distribution: {np.bincount(y)}")
        
        return X, y
    
    def _extract_numerical_features(self, row):
        """Extract comprehensive numerical features from a job posting"""
        
        title = str(row['title'])
        description = str(row['description'])
        company = str(row['company_name'])
        location = str(row['location'])
        requirements = str(row['requirements'])
        benefits = str(row['benefits'])
        
        features = [
            # Salary features
            float(row['salary_min']) if pd.notna(row['salary_min']) else 0,
            float(row['salary_max']) if pd.notna(row['salary_max']) else 0,
            float(row['salary_max']) - float(row['salary_min']) if pd.notna(row['salary_max']) and pd.notna(row['salary_min']) else 0,
            
            # Text length features
            len(title),
            len(description),
            len(requirements),
            len(benefits),
            len(company),
            len(location),
            
            # Word count features
            len(title.split()),
            len(description.split()),
            len(requirements.split()),
            
            # Punctuation features
            title.count('!'),
            title.count('?'),
            title.count('$'),
            description.count('!'),
            description.count('?'),
            description.count('$'),
            
            # Capitalization features
            len(re.findall(r'[A-Z]{2,}', title)),  # ALL CAPS words
            len(re.findall(r'[A-Z]{3,}', description)),
            sum(1 for c in title if c.isupper()) / max(len(title), 1),  # Caps ratio
            
            # Suspicious pattern features
            1 if re.search(r'\$\d+.*week', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*hour', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*day', title + description, re.I) else 0,
            1 if 'work from home' in (title + description).lower() else 0,
            1 if 'no experience' in (title + description).lower() else 0,
            1 if 'guaranteed' in (title + description).lower() else 0,
            1 if 'urgent' in (title + description).lower() else 0,
            1 if 'limited time' in (title + description).lower() else 0,
            1 if 'act now' in (title + description).lower() else 0,
            1 if 'amazing opportunity' in (title + description).lower() else 0,
            
            # Email and contact features
            1 if '@gmail.com' in str(row.get('contact_email', '')) else 0,
            1 if '@yahoo.com' in str(row.get('contact_email', '')) else 0,
            1 if str(row.get('contact_phone', '')) == '' else 0,
            
            # Employment type features
            1 if row.get('employment_type') == 'part_time' else 0,
            1 if row.get('employment_type') == 'freelance' else 0,
            1 if row.get('remote_work', False) else 0,
            
            # Fraud indicators count (if available)
            len(row.get('fraud_indicators_parsed', [])),
        ]
        
        return features
    
    def _get_numerical_feature_names(self):
        """Get names for numerical features"""
        return [
            'salary_min', 'salary_max', 'salary_range',
            'title_length', 'description_length', 'requirements_length', 'benefits_length',
            'company_length', 'location_length',
            'title_words', 'description_words', 'requirements_words',
            'title_exclamations', 'title_questions', 'title_dollars',
            'description_exclamations', 'description_questions', 'description_dollars',
            'title_caps_words', 'description_caps_words', 'caps_ratio',
            'weekly_salary_pattern', 'hourly_salary_pattern', 'daily_salary_pattern',
            'work_from_home', 'no_experience', 'guaranteed', 'urgent',
            'limited_time', 'act_now', 'amazing_opportunity',
            'gmail_email', 'yahoo_email', 'missing_phone',
            'part_time', 'freelance', 'remote_work',
            'fraud_indicators_count'
        ]
    
    def train_advanced_models(self, X, y):
        """Train multiple ML models with hyperparameter tuning"""
        
        print("🎯 Training advanced ML models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Define models with hyperparameter grids
        model_configs = {
            'random_forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2],
                    'class_weight': ['balanced']
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 1.0]
                }
            },
            'svm': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto'],
                    'class_weight': ['balanced']
                }
            },
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga'],
                    'class_weight': ['balanced']
                }
            },
            'neural_network': {
                'model': MLPClassifier(random_state=42, max_iter=500),
                'params': {
                    'hidden_layer_sizes': [(100,), (100, 50), (200, 100)],
                    'alpha': [0.0001, 0.001, 0.01],
                    'learning_rate': ['constant', 'adaptive']
                }
            }
        }
        
        results = {}
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, config in model_configs.items():
            print(f"\n   🔄 Training {name}...")
            
            # Hyperparameter tuning
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=cv,
                scoring='f1',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            
            # Evaluate on test set
            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            f1 = f1_score(y_test, y_pred)
            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            
            # Cross-validation scores
            cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv, scoring='f1')
            
            self.models[name] = best_model
            results[name] = {
                'f1': f1,
                'accuracy': accuracy,
                'auc': auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'best_params': grid_search.best_params_
            }
            
            print(f"      F1: {f1:.3f}, Accuracy: {accuracy:.3f}, AUC: {auc:.3f}")
            print(f"      CV F1: {cv_scores.mean():.3f}±{cv_scores.std():.3f}")
        
        # Create ensemble model
        print(f"\n   🤖 Creating ensemble model...")
        ensemble_models = [
            ('rf', self.models['random_forest']),
            ('gb', self.models['gradient_boosting']),
            ('svm', self.models['svm']),
            ('lr', self.models['logistic_regression'])
        ]
        
        ensemble = VotingClassifier(
            estimators=ensemble_models,
            voting='soft'
        )
        
        ensemble.fit(X_train, y_train)
        
        # Evaluate ensemble
        y_pred_ensemble = ensemble.predict(X_test)
        y_prob_ensemble = ensemble.predict_proba(X_test)[:, 1]
        
        f1_ensemble = f1_score(y_test, y_pred_ensemble)
        accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
        auc_ensemble = roc_auc_score(y_test, y_prob_ensemble)
        
        self.models['ensemble'] = ensemble
        results['ensemble'] = {
            'f1': f1_ensemble,
            'accuracy': accuracy_ensemble,
            'auc': auc_ensemble,
            'cv_mean': None,
            'cv_std': None,
            'best_params': 'Ensemble of best models'
        }
        
        print(f"      Ensemble F1: {f1_ensemble:.3f}, Accuracy: {accuracy_ensemble:.3f}, AUC: {auc_ensemble:.3f}")
        
        # Select best model
        best_f1 = max(results.values(), key=lambda x: x['f1'])['f1']
        self.best_model = max(results.keys(), key=lambda k: results[k]['f1'])
        
        print(f"\n✅ Best model: {self.best_model} (F1: {best_f1:.3f})")
        
        return results, X_test, y_test
    
    def analyze_feature_importance(self):
        """Analyze and display feature importance"""
        
        print("\n📊 Feature Importance Analysis")
        print("-" * 40)
        
        if self.best_model in ['random_forest', 'gradient_boosting']:
            model = self.models[self.best_model]
            importances = model.feature_importances_
            
            # Get top features
            feature_importance_pairs = list(zip(self.feature_names, importances))
            feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
            
            print(f"Top 15 most important features ({self.best_model}):")
            for i, (feature, importance) in enumerate(feature_importance_pairs[:15]):
                print(f"  {i+1:2d}. {feature:30s}: {importance:.4f}")
        
        else:
            print(f"Feature importance not available for {self.best_model}")
    
    def save_models(self):
        """Save trained models and preprocessing components"""
        
        print("\n💾 Saving trained models...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save models
        for name, model in self.models.items():
            filename = f"ml_models/trained_models/fraud_detector_{name}_{timestamp}.joblib"
            joblib.dump(model, filename)
            print(f"   Saved {name}: {filename}")
        
        # Save preprocessing components
        preprocessing_data = {
            'vectorizers': self.vectorizers,
            'scalers': self.scalers,
            'feature_names': self.feature_names,
            'best_model': self.best_model,
            'timestamp': timestamp
        }
        
        preprocessing_file = f"ml_models/trained_models/preprocessing_{timestamp}.joblib"
        joblib.dump(preprocessing_data, preprocessing_file)
        print(f"   Saved preprocessing: {preprocessing_file}")
        
        return timestamp
    
    def generate_detailed_report(self, results, X_test, y_test):
        """Generate detailed performance report"""
        
        print("\n" + "="*60)
        print("ADVANCED ML TRAINING RESULTS")
        print("="*60)
        
        print(f"\nDataset Information:")
        print(f"  Training samples: {len(X_test) * 4}")  # Approximate (80% train)
        print(f"  Test samples: {len(X_test)}")
        print(f"  Total features: {X_test.shape[1]}")
        print(f"  Fraud rate: {y_test.mean():.1%}")
        
        print(f"\nModel Performance:")
        print("-" * 30)
        
        for model_name, metrics in results.items():
            print(f"{model_name.upper()}:")
            print(f"  F1 Score:     {metrics['f1']:.3f}")
            print(f"  Accuracy:     {metrics['accuracy']:.3f}")
            print(f"  AUC Score:    {metrics['auc']:.3f}")
            if metrics['cv_mean']:
                print(f"  CV F1:        {metrics['cv_mean']:.3f}±{metrics['cv_std']:.3f}")
            print()
        
        # Detailed classification report for best model
        print(f"Detailed Report for Best Model ({self.best_model}):")
        print("-" * 50)
        
        best_model_obj = self.models[self.best_model]
        y_pred = best_model_obj.predict(X_test)
        
        print(classification_report(y_test, y_pred, 
                                  target_names=['Legitimate', 'Fraudulent']))
        
        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"  True Negatives:  {cm[0,0]:3d}  |  False Positives: {cm[0,1]:3d}")
        print(f"  False Negatives: {cm[1,0]:3d}  |  True Positives:  {cm[1,1]:3d}")
        
        return results


def main():
    """Main training function"""
    
    print("🚀 Starting Advanced ML Training for JobGuard Pro")
    print("=" * 55)
    
    # Initialize trainer
    trainer = AdvancedJobFraudTrainer()
    
    # Load and prepare data
    df = trainer.load_and_prepare_data()
    
    # Extract features
    X, y = trainer.extract_advanced_features(df)
    
    # Train models
    results, X_test, y_test = trainer.train_advanced_models(X, y)
    
    # Analyze features
    trainer.analyze_feature_importance()
    
    # Save models
    timestamp = trainer.save_models()
    
    # Generate report
    trainer.generate_detailed_report(results, X_test, y_test)
    
    print(f"\n🎉 Training completed successfully!")
    print(f"Models saved with timestamp: {timestamp}")
    print(f"Best performing model: {trainer.best_model}")
    
    return trainer, results


if __name__ == '__main__':
    trainer, results = main()