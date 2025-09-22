#!/usr/bin/env python
"""
Production ML Fraud Detector
============================

This script loads the trained models and provides a production-ready
fraud detection system for your Django application.
"""

import pandas as pd
import numpy as np
import re
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ProductionFraudDetector:
    """Production-ready fraud detection system using trained ML models"""
    
    def __init__(self, model_timestamp="20250922_132243"):
        self.model_timestamp = model_timestamp
        self.models = {}
        self.preprocessing = None
        self.vectorizer = None
        self.scaler = None
        self.best_model_name = None
        self.load_trained_models()
    
    def load_trained_models(self):
        """Load all trained models and preprocessing components"""
        
        print(f"📥 Loading trained models (timestamp: {self.model_timestamp})...")
        
        try:
            # Load preprocessing components
            preprocessing_file = f"ml_models/trained_models/enhanced_preprocessing_{self.model_timestamp}.joblib"
            self.preprocessing = joblib.load(preprocessing_file)
            
            self.vectorizer = self.preprocessing['vectorizer']
            self.scaler = self.preprocessing['scaler']
            self.best_model_name = self.preprocessing['best_model']
            
            print(f"✅ Preprocessing loaded, best model: {self.best_model_name}")
            
            # Load all models
            model_names = ['random_forest', 'gradient_boosting', 'svm', 'logistic_regression']
            
            for model_name in model_names:
                model_file = f"ml_models/trained_models/enhanced_{model_name}_{self.model_timestamp}.joblib"
                try:
                    self.models[model_name] = joblib.load(model_file)
                    print(f"✅ Loaded {model_name}")
                except FileNotFoundError:
                    print(f"⚠️  Could not load {model_name}")
            
            print(f"📊 Loaded {len(self.models)} models successfully")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def predict_fraud(self, job_data):
        """
        Predict if a job posting is fraudulent
        
        Args:
            job_data (dict): Dictionary containing job posting information
                Required keys: title, description, company_name, location, salary_min, salary_max
        
        Returns:
            dict: Prediction results with probability, confidence, and explanations
        """
        
        try:
            # Prepare job data for prediction
            job_df = self._prepare_job_data(job_data)
            
            # Extract features
            X = self._extract_features(job_df)
            
            # Get predictions from all models
            predictions = {}
            probabilities = {}
            
            for model_name, model in self.models.items():
                pred = model.predict(X)[0]
                prob = model.predict_proba(X)[0][1]  # Probability of fraud
                
                predictions[model_name] = bool(pred)
                probabilities[model_name] = float(prob)
            
            # Use best model for final prediction
            best_model = self.models[self.best_model_name]
            final_prediction = bool(best_model.predict(X)[0])
            final_probability = float(best_model.predict_proba(X)[0][1])
            
            # Calculate ensemble prediction (weighted average)
            weights = {
                'random_forest': 0.3,
                'gradient_boosting': 0.3,
                'svm': 0.2,
                'logistic_regression': 0.2
            }
            
            ensemble_probability = sum(
                probabilities.get(name, 0) * weight 
                for name, weight in weights.items()
                if name in probabilities
            )
            
            # Generate risk assessment
            risk_level = self._assess_risk_level(ensemble_probability)
            risk_factors = self._identify_risk_factors(job_data)
            confidence_score = max(ensemble_probability, 1 - ensemble_probability)
            
            # Prepare result
            result = {
                'is_fraudulent': final_prediction,
                'fraud_probability': ensemble_probability,
                'confidence_score': confidence_score,
                'risk_level': risk_level,
                'risk_factors': risk_factors,
                'model_predictions': predictions,
                'model_probabilities': probabilities,
                'best_model_used': self.best_model_name,
                'processing_timestamp': datetime.now().isoformat(),
                'explanation': {
                    'primary_concerns': risk_factors[:3] if risk_factors else [],
                    'recommendation': self._get_recommendation(ensemble_probability, risk_factors)
                }
            }
            
            return result
            
        except Exception as e:
            return {
                'error': f"Prediction failed: {str(e)}",
                'is_fraudulent': None,
                'fraud_probability': None,
                'confidence_score': 0.0
            }
    
    def _prepare_job_data(self, job_data):
        """Prepare job data for feature extraction"""
        
        # Ensure all required fields are present
        required_fields = ['title', 'description', 'company_name', 'location', 'salary_min', 'salary_max']
        
        for field in required_fields:
            if field not in job_data:
                job_data[field] = '' if field in ['title', 'description', 'company_name', 'location'] else 0
        
        # Convert to DataFrame
        job_df = pd.DataFrame([job_data])
        
        # Fill missing values
        job_df['title'] = job_df['title'].fillna('').astype(str)
        job_df['description'] = job_df['description'].fillna('').astype(str)
        job_df['company_name'] = job_df['company_name'].fillna('').astype(str)
        job_df['location'] = job_df['location'].fillna('').astype(str)
        job_df['salary_min'] = pd.to_numeric(job_df['salary_min'], errors='coerce').fillna(0)
        job_df['salary_max'] = pd.to_numeric(job_df['salary_max'], errors='coerce').fillna(0)
        
        return job_df
    
    def _extract_features(self, job_df):
        """Extract features using the same process as training"""
        
        # Combine text fields
        job_df['combined_text'] = (
            job_df['title'].fillna('') + ' ' + 
            job_df['description'].fillna('')
        )
        
        # Text features using trained vectorizer
        text_features = self.vectorizer.transform(job_df['combined_text']).toarray()
        
        # Numerical features
        numerical_features = []
        for _, row in job_df.iterrows():
            features = self._extract_numerical_features_enhanced(row)
            numerical_features.append(features)
        
        numerical_features = np.array(numerical_features)
        
        # Scale numerical features using trained scaler
        numerical_features_scaled = self.scaler.transform(numerical_features)
        
        # Combine features
        X = np.hstack([text_features, numerical_features_scaled])
        
        return X
    
    def _extract_numerical_features_enhanced(self, row):
        """Extract the same numerical features used in training"""
        
        title = str(row['title'])
        description = str(row['description'])
        company = str(row['company_name'])
        location = str(row['location'])
        
        # Salary features
        salary_min = float(row['salary_min']) if pd.notna(row['salary_min']) else 0
        salary_max = float(row['salary_max']) if pd.notna(row['salary_max']) else 0
        salary_range = salary_max - salary_min
        
        features = [
            # Basic salary features
            salary_min, salary_max, salary_range,
            
            # Text length features
            len(title), len(description), len(company), len(location),
            
            # Word count features
            len(title.split()), len(description.split()),
            
            # Punctuation analysis
            title.count('!'), title.count('?'), title.count('$'),
            description.count('!'), description.count('?'), description.count('$'),
            
            # Capitalization analysis
            len(re.findall(r'[A-Z]{2,}', title)),
            len(re.findall(r'[A-Z]{3,}', description)),
            sum(1 for c in title if c.isupper()) / max(len(title), 1),
            
            # Suspicious pattern detection
            1 if re.search(r'\$\d+.*week', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*hour', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*day', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*month', title + description, re.I) else 0,
            
            # Fraud keyword detection
            1 if 'work from home' in (title + description).lower() else 0,
            1 if 'no experience' in (title + description).lower() else 0,
            1 if 'guaranteed' in (title + description).lower() else 0,
            1 if 'urgent' in (title + description).lower() else 0,
            1 if 'limited time' in (title + description).lower() else 0,
            1 if 'act now' in (title + description).lower() else 0,
            1 if 'amazing opportunity' in (title + description).lower() else 0,
            1 if 'easy money' in (title + description).lower() else 0,
            1 if 'processing fee' in (title + description).lower() else 0,
            1 if 'wire money' in (title + description).lower() else 0,
            1 if 'send money' in (title + description).lower() else 0,
            1 if 'activation fee' in (title + description).lower() else 0,
            
            # Salary reasonableness
            1 if salary_min > 200000 else 0,
            1 if salary_max > 300000 else 0,
            1 if salary_range == 0 and salary_min > 0 else 0,
            
            # Company analysis
            1 if 'llc' in company.lower() and len(company.split()) <= 2 else 0,
            1 if any(word in company.lower() for word in ['quick', 'fast', 'easy', 'money']) else 0,
            
            # Location analysis
            1 if location.lower() in ['remote', 'anywhere', 'home', 'online'] else 0,
        ]
        
        return features
    
    def _assess_risk_level(self, probability):
        """Assess risk level based on fraud probability"""
        if probability >= 0.8:
            return "VERY HIGH"
        elif probability >= 0.6:
            return "HIGH"
        elif probability >= 0.4:
            return "MEDIUM"
        elif probability >= 0.2:
            return "LOW"
        else:
            return "VERY LOW"
    
    def _identify_risk_factors(self, job_data):
        """Identify specific risk factors in the job posting"""
        
        risk_factors = []
        
        title = str(job_data.get('title', '')).lower()
        description = str(job_data.get('description', '')).lower()
        company = str(job_data.get('company_name', '')).lower()
        salary_min = job_data.get('salary_min', 0)
        salary_max = job_data.get('salary_max', 0)
        
        # Check for excessive punctuation
        if title.count('!') >= 3:
            risk_factors.append("Excessive exclamation marks in title")
        
        # Check for urgent language
        if any(word in title for word in ['urgent', 'immediate', 'act now']):
            risk_factors.append("Uses urgency language")
        
        # Check for suspicious keywords
        suspicious_keywords = ['guaranteed', 'easy money', 'work from home', 'no experience']
        for keyword in suspicious_keywords:
            if keyword in title or keyword in description:
                risk_factors.append(f"Contains suspicious keyword: '{keyword}'")
        
        # Check for unrealistic salary
        if salary_min > 200000 or salary_max > 300000:
            risk_factors.append("Unrealistic salary promises")
        
        # Check for fee-related terms
        fee_terms = ['processing fee', 'activation fee', 'wire money', 'send money']
        for term in fee_terms:
            if term in description:
                risk_factors.append(f"Requests upfront payment: '{term}'")
        
        # Check for suspicious company names
        if any(word in company for word in ['quick', 'fast', 'easy', 'money']):
            risk_factors.append("Suspicious company name")
        
        # Check for vague location
        location = str(job_data.get('location', '')).lower()
        if location in ['remote', 'anywhere', 'online', 'home']:
            risk_factors.append("Vague or suspicious location")
        
        return risk_factors
    
    def _get_recommendation(self, probability, risk_factors):
        """Get recommendation based on analysis"""
        
        if probability >= 0.8:
            return "REJECT - High fraud probability with multiple red flags"
        elif probability >= 0.6:
            return "INVESTIGATE - Several suspicious indicators present"
        elif probability >= 0.4:
            return "REVIEW - Some concerns, manual review recommended"
        elif len(risk_factors) > 0:
            return "CAUTION - Low fraud probability but some risk factors present"
        else:
            return "APPROVE - Appears to be legitimate job posting"
    
    def batch_predict(self, job_list):
        """Predict fraud for multiple job postings"""
        
        results = []
        
        for i, job_data in enumerate(job_list):
            try:
                result = self.predict_fraud(job_data)
                result['job_index'] = i
                results.append(result)
            except Exception as e:
                results.append({
                    'job_index': i,
                    'error': str(e),
                    'is_fraudulent': None
                })
        
        return results
    
    def get_model_info(self):
        """Get information about loaded models"""
        
        return {
            'model_timestamp': self.model_timestamp,
            'best_model': self.best_model_name,
            'available_models': list(self.models.keys()),
            'total_models': len(self.models),
            'vectorizer_features': len(self.vectorizer.get_feature_names_out()) if self.vectorizer else 0,
            'numerical_features': 40,
            'total_features': len(self.vectorizer.get_feature_names_out()) + 40 if self.vectorizer else 0
        }


def test_production_system():
    """Test the production fraud detection system"""
    
    print("🧪 Testing Production Fraud Detection System")
    print("=" * 50)
    
    # Initialize detector
    detector = ProductionFraudDetector()
    
    # Test cases
    test_jobs = [
        {
            'title': 'Senior Software Engineer',
            'description': 'Join our development team to build scalable web applications. Requirements: 5+ years Python experience, Bachelor degree in CS.',
            'company_name': 'TechCorp Inc',
            'location': 'San Francisco, CA',
            'salary_min': 120000,
            'salary_max': 160000
        },
        {
            'title': 'Data Scientist',
            'description': 'Analyze large datasets and build machine learning models. PhD in Statistics preferred.',
            'company_name': 'DataTech Solutions',
            'location': 'New York, NY',
            'salary_min': 100000,
            'salary_max': 140000
        },
        {
            'title': 'URGENT!!! Work From Home - Make $5000/Week!!!',
            'description': 'AMAZING OPPORTUNITY!!! Make HUGE money working from home! NO EXPERIENCE needed! Send $50 processing fee to start immediately!',
            'company_name': 'QuickCash LLC',
            'location': 'Remote',
            'salary_min': 260000,
            'salary_max': 260000
        },
        {
            'title': 'Easy Money!!! $100/hour GUARANTEED!!!',
            'description': 'Work just 2 hours daily! GUARANTEED income! Wire $100 activation fee to start earning immediately!',
            'company_name': 'Fast Money Co',
            'location': 'Anywhere',
            'salary_min': 200000,
            'salary_max': 200000
        }
    ]
    
    print(f"\nTesting {len(test_jobs)} job postings...")
    
    for i, job in enumerate(test_jobs, 1):
        print(f"\n{'='*60}")
        print(f"TEST CASE {i}: {job['title'][:40]}...")
        print('='*60)
        
        result = detector.predict_fraud(job)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
            continue
        
        print(f"📊 PREDICTION: {'🚨 FRAUDULENT' if result['is_fraudulent'] else '✅ LEGITIMATE'}")
        print(f"📈 Fraud Probability: {result['fraud_probability']:.1%}")
        print(f"🎯 Confidence Score: {result['confidence_score']:.1%}")
        print(f"⚠️  Risk Level: {result['risk_level']}")
        print(f"🤖 Best Model Used: {result['best_model_used']}")
        
        if result['risk_factors']:
            print(f"🚨 Risk Factors:")
            for factor in result['risk_factors']:
                print(f"   • {factor}")
        
        print(f"💡 Recommendation: {result['explanation']['recommendation']}")
        
        print(f"\n📋 Model Predictions:")
        for model_name, prediction in result['model_predictions'].items():
            prob = result['model_probabilities'][model_name]
            print(f"   {model_name}: {'FRAUD' if prediction else 'LEGIT'} ({prob:.1%})")
    
    # Show model information
    print(f"\n{'='*60}")
    print("MODEL INFORMATION")
    print('='*60)
    
    model_info = detector.get_model_info()
    print(f"Model Timestamp: {model_info['model_timestamp']}")
    print(f"Best Model: {model_info['best_model']}")
    print(f"Available Models: {', '.join(model_info['available_models'])}")
    print(f"Total Features: {model_info['total_features']}")
    
    print(f"\n🎉 Production system test completed successfully!")
    
    return detector


if __name__ == '__main__':
    detector = test_production_system()