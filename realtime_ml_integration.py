#!/usr/bin/env python
"""
Real-Time Data Integration for JobGuard Pro ML System
====================================================

This script integrates the ML fraud detection with your actual Django database,
using real job postings instead of static sample data.
"""

import os
import sys
import django
from datetime import datetime
import pandas as pd
import numpy as np

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

# Import Django models
from ml_models.models import JobPosting, FraudPrediction, MLModel

# Import our ML components
import joblib


class RealTimeMLIntegration:
    """Integration class for real-time ML fraud detection with Django"""
    
    def __init__(self, model_timestamp="20250922_132243"):
        self.model_timestamp = model_timestamp
        self.models = {}
        self.preprocessing = None
        self.load_ml_models()
    
    def load_ml_models(self):
        """Load the trained ML models"""
        
        print("📥 Loading trained ML models...")
        
        try:
            # Load preprocessing components
            preprocessing_file = f"ml_models/trained_models/enhanced_preprocessing_{self.model_timestamp}.joblib"
            self.preprocessing = joblib.load(preprocessing_file)
            
            # Load best model
            best_model_name = self.preprocessing['best_model']
            model_file = f"ml_models/trained_models/enhanced_{best_model_name}_{self.model_timestamp}.joblib"
            self.best_model = joblib.load(model_file)
            
            print(f"✅ Loaded {best_model_name} model successfully")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def get_real_job_postings(self, limit=None):
        """Get real job postings from Django database"""
        
        print("📊 Fetching real job postings from database...")
        
        # Get job postings from your Django model
        queryset = JobPosting.objects.all().order_by('-created_at')
        
        if limit:
            queryset = queryset[:limit]
        
        job_postings = list(queryset)
        print(f"Found {len(job_postings)} job postings in database")
        
        if not job_postings:
            print("⚠️  No job postings found in database!")
            return []
        
        return job_postings
    
    def convert_django_to_ml_format(self, job_postings):
        """Convert Django job posting objects to ML-ready format"""
        
        print("🔄 Converting Django data to ML format...")
        
        ml_data = []
        
        for job in job_postings:
            # Extract data from Django model
            job_data = {
                'id': job.id,
                'title': job.title or '',
                'description': job.description or '',
                'company_name': job.company_name or '',
                'location': job.location or '',
                'salary_min': float(job.salary_min or 0),
                'salary_max': float(job.salary_max or 0),
                'requirements': job.requirements or '',
                'benefits': job.benefits or '',
                'employment_type': job.employment_type or '',
                'experience_level': job.experience_level or '',
                'contact_email': job.contact_email or '',
                'contact_phone': job.contact_phone or '',
                'remote_work': bool(job.remote_work),
                'posted_date': job.posted_date,
                'created_at': job.created_at,
                
                # We don't have fraud labels yet - that's what ML will predict
                'is_fraudulent': None
            }
            
            ml_data.append(job_data)
        
        print(f"✅ Converted {len(ml_data)} job postings to ML format")
        return ml_data
    
    def predict_fraud_for_real_data(self, job_data):
        """Predict fraud for a single real job posting"""
        
        # Prepare data for ML prediction
        job_df = pd.DataFrame([job_data])
        job_df['combined_text'] = (
            job_df['title'].fillna('') + ' ' + 
            job_df['description'].fillna('')
        )
        
        # Extract features using trained components
        vectorizer = self.preprocessing['vectorizer']
        scaler = self.preprocessing['scaler']
        
        # Text features
        text_features = vectorizer.transform(job_df['combined_text']).toarray()
        
        # Numerical features (same as training)
        numerical_features = self._extract_numerical_features(job_data)
        numerical_features_scaled = scaler.transform([numerical_features])
        
        # Combine features
        X = np.hstack([text_features, numerical_features_scaled])
        
        # Make prediction
        prediction = self.best_model.predict(X)[0]
        probability = self.best_model.predict_proba(X)[0][1]
        
        return {
            'is_fraudulent': bool(prediction),
            'fraud_probability': float(probability),
            'confidence_score': float(max(probability, 1 - probability)),
            'risk_level': self._get_risk_level(probability),
            'risk_factors': self._identify_risk_factors(job_data)
        }
    
    def _extract_numerical_features(self, job_data):
        """Extract numerical features (same as training)"""
        
        title = str(job_data.get('title', ''))
        description = str(job_data.get('description', ''))
        company = str(job_data.get('company_name', ''))
        location = str(job_data.get('location', ''))
        salary_min = float(job_data.get('salary_min', 0))
        salary_max = float(job_data.get('salary_max', 0))
        
        import re
        
        features = [
            # Salary features
            salary_min, salary_max, salary_max - salary_min,
            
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
            
            # Pattern detection
            1 if re.search(r'\$\d+.*week', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*hour', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*day', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*month', title + description, re.I) else 0,
            
            # Keyword detection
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
            
            # Salary analysis
            1 if salary_min > 200000 else 0,
            1 if salary_max > 300000 else 0,
            1 if (salary_max - salary_min) == 0 and salary_min > 0 else 0,
            
            # Company analysis
            1 if 'llc' in company.lower() and len(company.split()) <= 2 else 0,
            1 if any(word in company.lower() for word in ['quick', 'fast', 'easy', 'money']) else 0,
            
            # Location analysis
            1 if location.lower() in ['remote', 'anywhere', 'home', 'online'] else 0,
        ]
        
        return features
    
    def _get_risk_level(self, probability):
        """Get risk level based on probability"""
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
        """Identify risk factors in job posting"""
        
        risk_factors = []
        
        title = str(job_data.get('title', '')).lower()
        description = str(job_data.get('description', '')).lower()
        salary_min = job_data.get('salary_min', 0)
        salary_max = job_data.get('salary_max', 0)
        
        # Check various risk factors
        if title.count('!') >= 3:
            risk_factors.append("Excessive exclamation marks")
        
        if any(word in title + description for word in ['urgent', 'guaranteed', 'easy money']):
            risk_factors.append("Suspicious keywords detected")
        
        if salary_min > 200000 or salary_max > 300000:
            risk_factors.append("Unrealistic salary promises")
        
        if any(term in description for term in ['processing fee', 'wire money', 'send money']):
            risk_factors.append("Requests upfront payment")
        
        return risk_factors
    
    def analyze_all_real_jobs(self, save_results=True):
        """Analyze all real job postings in the database"""
        
        print("🎯 Starting real-time fraud analysis for all job postings...")
        
        # Get real job postings
        job_postings = self.get_real_job_postings()
        
        if not job_postings:
            print("No job postings to analyze")
            return []
        
        # Convert to ML format
        ml_data = self.convert_django_to_ml_format(job_postings)
        
        # Analyze each job
        results = []
        
        for i, job_data in enumerate(ml_data):
            print(f"Analyzing job {i+1}/{len(ml_data)}: {job_data['title'][:50]}...")
            
            try:
                # Get ML prediction
                prediction = self.predict_fraud_for_real_data(job_data)
                
                # Combine with original data
                result = {
                    **job_data,
                    **prediction,
                    'analysis_date': datetime.now()
                }
                
                results.append(result)
                
                # Save to database if requested
                if save_results:
                    self.save_prediction_to_db(job_data['id'], prediction)
                
            except Exception as e:
                print(f"Error analyzing job {job_data['id']}: {e}")
                continue
        
        print(f"✅ Analysis complete! Processed {len(results)} job postings")
        return results
    
    def save_prediction_to_db(self, job_id, prediction):
        """Save ML prediction to database"""
        
        try:
            # Get the job posting
            job_posting = JobPosting.objects.get(id=job_id)
            
            # Create or update fraud prediction
            fraud_prediction, created = FraudPrediction.objects.get_or_create(
                job_posting=job_posting,
                defaults={
                    'is_fraudulent': prediction['is_fraudulent'],
                    'confidence_score': prediction['confidence_score'],
                    'risk_level': prediction['risk_level'],
                    'risk_factors': prediction['risk_factors'],
                    'model_version': self.model_timestamp,
                    'prediction_date': datetime.now()
                }
            )
            
            if not created:
                # Update existing prediction
                fraud_prediction.is_fraudulent = prediction['is_fraudulent']
                fraud_prediction.confidence_score = prediction['confidence_score']
                fraud_prediction.risk_level = prediction['risk_level']
                fraud_prediction.risk_factors = prediction['risk_factors']
                fraud_prediction.model_version = self.model_timestamp
                fraud_prediction.prediction_date = datetime.now()
                fraud_prediction.save()
            
        except Exception as e:
            print(f"Error saving prediction for job {job_id}: {e}")
    
    def get_fraud_statistics(self):
        """Get fraud statistics from real data analysis"""
        
        # Get all predictions
        predictions = FraudPrediction.objects.filter(
            model_version=self.model_timestamp
        )
        
        total_jobs = predictions.count()
        fraudulent_jobs = predictions.filter(is_fraudulent=True).count()
        
        if total_jobs == 0:
            return {
                'total_jobs': 0,
                'fraudulent_jobs': 0,
                'fraud_rate': 0,
                'high_risk_jobs': 0
            }
        
        fraud_rate = fraudulent_jobs / total_jobs
        high_risk_jobs = predictions.filter(
            risk_level__in=['HIGH', 'VERY HIGH']
        ).count()
        
        return {
            'total_jobs': total_jobs,
            'fraudulent_jobs': fraudulent_jobs,
            'fraud_rate': fraud_rate,
            'high_risk_jobs': high_risk_jobs,
            'legitimate_jobs': total_jobs - fraudulent_jobs
        }
    
    def generate_real_data_report(self, results):
        """Generate a comprehensive report of real data analysis"""
        
        print("\n" + "="*60)
        print("REAL-TIME FRAUD DETECTION RESULTS")
        print("="*60)
        
        if not results:
            print("No results to report")
            return
        
        # Calculate statistics
        total_jobs = len(results)
        fraudulent_jobs = sum(1 for r in results if r['is_fraudulent'])
        fraud_rate = fraudulent_jobs / total_jobs if total_jobs > 0 else 0
        
        high_risk_jobs = sum(1 for r in results if r['risk_level'] in ['HIGH', 'VERY HIGH'])
        
        print(f"\nDataset Analysis:")
        print(f"  Total job postings analyzed: {total_jobs}")
        print(f"  Fraudulent jobs detected: {fraudulent_jobs}")
        print(f"  Fraud rate: {fraud_rate:.1%}")
        print(f"  High-risk jobs: {high_risk_jobs}")
        print(f"  Legitimate jobs: {total_jobs - fraudulent_jobs}")
        
        # Show some examples
        print(f"\nFraudulent Jobs Detected:")
        print("-" * 30)
        
        fraud_examples = [r for r in results if r['is_fraudulent']][:5]
        for i, job in enumerate(fraud_examples, 1):
            print(f"{i}. {job['title'][:50]}...")
            print(f"   Company: {job['company_name']}")
            print(f"   Confidence: {job['confidence_score']:.1%}")
            print(f"   Risk Factors: {', '.join(job['risk_factors'][:2])}")
            print()
        
        # Show high-confidence legitimate jobs
        print(f"High-Confidence Legitimate Jobs:")
        print("-" * 35)
        
        legit_examples = [r for r in results if not r['is_fraudulent'] and r['confidence_score'] > 0.9][:3]
        for i, job in enumerate(legit_examples, 1):
            print(f"{i}. {job['title'][:50]}...")
            print(f"   Company: {job['company_name']}")
            print(f"   Confidence: {job['confidence_score']:.1%}")
            print()
        
        print("✅ Real-time fraud detection analysis completed!")


def main():
    """Main function to run real-time data analysis"""
    
    print("🚀 JobGuard Pro Real-Time Data Integration")
    print("=" * 50)
    
    try:
        # Initialize ML integration
        ml_integration = RealTimeMLIntegration()
        
        # Analyze all real job postings
        results = ml_integration.analyze_all_real_jobs(save_results=True)
        
        # Generate report
        ml_integration.generate_real_data_report(results)
        
        # Get fraud statistics
        stats = ml_integration.get_fraud_statistics()
        
        print(f"\n📊 Database Statistics:")
        print(f"  Jobs analyzed: {stats['total_jobs']}")
        print(f"  Fraud detected: {stats['fraudulent_jobs']} ({stats['fraud_rate']:.1%})")
        print(f"  High-risk jobs: {stats['high_risk_jobs']}")
        
        print(f"\n🎉 Real-time integration completed successfully!")
        print(f"Your JobGuard Pro is now using REAL data with ML fraud detection!")
        
        return results
        
    except Exception as e:
        print(f"❌ Error in real-time integration: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    results = main()