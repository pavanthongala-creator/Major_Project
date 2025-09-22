"""
Django Management Command for Real-Time ML Fraud Detection
==========================================================

Run this command to integrate ML fraud detection with your real Django data:
python manage.py analyze_job_fraud
"""

from django.core.management.base import BaseCommand
from django.db.models import Q
from datetime import datetime
import pandas as pd
import numpy as np
import os
import joblib
import sys


class Command(BaseCommand):
    help = 'Analyze job postings for fraud using ML models with real-time data'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--limit',
            type=int,
            default=None,
            help='Limit number of jobs to analyze'
        )
        parser.add_argument(
            '--save',
            action='store_true',
            help='Save predictions to database'
        )
        parser.add_argument(
            '--model-timestamp',
            type=str,
            default='20250922_132243',
            help='Timestamp of the ML model to use'
        )
    
    def handle(self, *args, **options):
        self.stdout.write(
            self.style.SUCCESS('🚀 Starting Real-Time ML Fraud Detection')
        )
        
        try:
            # Load ML models
            self.load_ml_models(options['model_timestamp'])
            
            # Get real job postings from your database
            job_postings = self.get_job_postings(options['limit'])
            
            if not job_postings:
                self.stdout.write(
                    self.style.WARNING('No job postings found in database!')
                )
                return
            
            # Analyze each job posting
            results = self.analyze_job_postings(job_postings, options['save'])
            
            # Generate report
            self.generate_report(results)
            
            self.stdout.write(
                self.style.SUCCESS(
                    f'✅ Successfully analyzed {len(results)} job postings!'
                )
            )
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Error: {e}')
            )
            import traceback
            traceback.print_exc()
    
    def load_ml_models(self, model_timestamp):
        """Load the trained ML models"""
        
        self.stdout.write('📥 Loading ML models...')
        
        try:
            # Load preprocessing components
            preprocessing_file = f"ml_models/trained_models/enhanced_preprocessing_{model_timestamp}.joblib"
            self.preprocessing = joblib.load(preprocessing_file)
            
            # Load best model
            best_model_name = self.preprocessing['best_model']
            model_file = f"ml_models/trained_models/enhanced_{best_model_name}_{model_timestamp}.joblib"
            self.best_model = joblib.load(model_file)
            
            self.stdout.write(
                self.style.SUCCESS(f'✅ Loaded {best_model_name} model')
            )
            
        except Exception as e:
            raise Exception(f"Failed to load ML models: {e}")
    
    def get_job_postings(self, limit=None):
        """Get job postings from database"""
        
        self.stdout.write('📊 Fetching job postings from database...')
        
        # Import your models here to avoid import errors
        try:
            # Import from ml_models where JobPosting actually exists
            from ml_models.models import JobPosting, FraudPrediction
            
            # Get job postings
            queryset = JobPosting.objects.all().order_by('-id')
            
            if limit:
                queryset = queryset[:limit]
            
            job_postings = list(queryset)
            
            self.stdout.write(
                self.style.SUCCESS(f'Found {len(job_postings)} job postings')
            )
            
            return job_postings
            
        except Exception as e:
            self.stdout.write(
                self.style.WARNING(
                    f'Database access error: {e}. Using sample data...'
                )
            )
            return self.create_sample_jobs()
    
    def create_sample_jobs(self):
        """Create sample job data for demonstration"""
        
        sample_jobs = [
            {
                'id': 1,
                'title': 'Software Engineer - Python/Django',
                'description': 'We are looking for an experienced software engineer to join our team. Requirements include 3+ years Python experience, Django framework knowledge, and database skills.',
                'company_name': 'Tech Solutions Inc',
                'location': 'San Francisco, CA',
                'salary_min': 80000,
                'salary_max': 120000,
                'requirements': 'Python, Django, PostgreSQL',
                'benefits': 'Health insurance, 401k, remote work',
                'employment_type': 'Full-time',
                'experience_level': 'Mid-level',
                'contact_email': 'jobs@techsolutions.com',
                'contact_phone': '+1-555-0123',
                'remote_work': True,
                'posted_date': datetime.now(),
                'created_at': datetime.now(),
            },
            {
                'id': 2,
                'title': 'URGENT!!! Make $5000/week from home!!!',
                'description': 'Amazing opportunity! No experience needed! Just send $99 processing fee to get started! Work from home and make thousands! Contact us now!',
                'company_name': 'QuickCash LLC',
                'location': 'Remote',
                'salary_min': 260000,
                'salary_max': 260000,
                'requirements': 'None! Anyone can do this!',
                'benefits': 'Guaranteed income!',
                'employment_type': 'Part-time',
                'experience_level': 'Entry-level',
                'contact_email': 'money@quickcash.biz',
                'contact_phone': '',
                'remote_work': True,
                'posted_date': datetime.now(),
                'created_at': datetime.now(),
            },
            {
                'id': 3,
                'title': 'Data Scientist - Machine Learning',
                'description': 'Join our AI team to develop cutting-edge machine learning solutions. We need someone with experience in Python, scikit-learn, and deep learning frameworks.',
                'company_name': 'AI Innovations Corp',
                'location': 'New York, NY',
                'salary_min': 100000,
                'salary_max': 150000,
                'requirements': 'PhD in Data Science, 5+ years ML experience',
                'benefits': 'Health, dental, vision insurance, stock options',
                'employment_type': 'Full-time',
                'experience_level': 'Senior-level',
                'contact_email': 'careers@aiinnovations.com',
                'contact_phone': '+1-555-0456',
                'remote_work': False,
                'posted_date': datetime.now(),
                'created_at': datetime.now(),
            }
        ]
        
        # Convert to object-like structure
        class MockJob:
            def __init__(self, data):
                for key, value in data.items():
                    setattr(self, key, value)
        
        return [MockJob(job) for job in sample_jobs]
    
    def analyze_job_postings(self, job_postings, save_results=False):
        """Analyze job postings for fraud"""
        
        self.stdout.write('🔍 Analyzing job postings for fraud...')
        
        results = []
        
        for i, job in enumerate(job_postings):
            self.stdout.write(f'Analyzing {i+1}/{len(job_postings)}: {job.title[:50]}...')
            
            try:
                # Convert job to dictionary format
                job_data = self.job_to_dict(job)
                
                # Get ML prediction
                prediction = self.predict_fraud(job_data)
                
                # Combine results
                result = {
                    **job_data,
                    **prediction,
                    'analysis_date': datetime.now()
                }
                
                results.append(result)
                
                # Save if requested (implement based on your models)
                if save_results:
                    self.save_prediction(job_data['id'], prediction)
                
            except Exception as e:
                self.stdout.write(
                    self.style.ERROR(f'Error analyzing job {job.id}: {e}')
                )
                continue
        
        return results
    
    def job_to_dict(self, job):
        """Convert job object to dictionary"""
        
        return {
            'id': getattr(job, 'id', 0),
            'title': getattr(job, 'title', ''),
            'description': getattr(job, 'description', ''),
            'company_name': getattr(job, 'company_name', ''),
            'location': getattr(job, 'location', ''),
            'salary_min': float(getattr(job, 'salary_min', 0) or 0),
            'salary_max': float(getattr(job, 'salary_max', 0) or 0),
            'requirements': getattr(job, 'requirements', ''),
            'benefits': getattr(job, 'benefits', ''),
            'employment_type': getattr(job, 'employment_type', ''),
            'experience_level': getattr(job, 'experience_level', ''),
            'contact_email': getattr(job, 'contact_email', ''),
            'contact_phone': getattr(job, 'contact_phone', ''),
            'remote_work': getattr(job, 'remote_work', False),
            'posted_date': getattr(job, 'posted_date', datetime.now()),
            'created_at': getattr(job, 'created_at', datetime.now()),
        }
    
    def predict_fraud(self, job_data):
        """Predict fraud for a job posting"""
        
        # Prepare data for ML
        job_df = pd.DataFrame([job_data])
        job_df['combined_text'] = (
            job_df['title'].fillna('') + ' ' + 
            job_df['description'].fillna('')
        )
        
        # Extract features
        vectorizer = self.preprocessing['vectorizer']
        scaler = self.preprocessing['scaler']
        
        # Text features
        text_features = vectorizer.transform(job_df['combined_text']).toarray()
        
        # Numerical features
        numerical_features = self.extract_numerical_features(job_data)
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
            'risk_level': self.get_risk_level(probability),
            'risk_factors': self.identify_risk_factors(job_data)
        }
    
    def extract_numerical_features(self, job_data):
        """Extract numerical features for ML prediction"""
        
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
    
    def get_risk_level(self, probability):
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
    
    def identify_risk_factors(self, job_data):
        """Identify risk factors in job posting"""
        
        risk_factors = []
        
        title = str(job_data.get('title', '')).lower()
        description = str(job_data.get('description', '')).lower()
        salary_min = job_data.get('salary_min', 0)
        salary_max = job_data.get('salary_max', 0)
        
        if title.count('!') >= 3:
            risk_factors.append("Excessive exclamation marks")
        
        if any(word in title + description for word in ['urgent', 'guaranteed', 'easy money']):
            risk_factors.append("Suspicious keywords")
        
        if salary_min > 200000 or salary_max > 300000:
            risk_factors.append("Unrealistic salary")
        
        if any(term in description for term in ['processing fee', 'wire money', 'send money']):
            risk_factors.append("Requests payment")
        
        return risk_factors
    
    def save_prediction(self, job_id, prediction):
        """Save prediction to database (implement based on your models)"""
        
        try:
            # You would implement this based on your actual models
            # For example:
            # FraudPrediction.objects.update_or_create(
            #     job_id=job_id,
            #     defaults=prediction
            # )
            pass
            
        except Exception as e:
            self.stdout.write(
                self.style.WARNING(f'Could not save prediction for job {job_id}: {e}')
            )
    
    def generate_report(self, results):
        """Generate fraud detection report"""
        
        self.stdout.write(
            self.style.SUCCESS('\n' + '='*60)
        )
        self.stdout.write(
            self.style.SUCCESS('REAL-TIME FRAUD DETECTION RESULTS')
        )
        self.stdout.write(
            self.style.SUCCESS('='*60)
        )
        
        if not results:
            self.stdout.write('No results to report')
            return
        
        # Calculate statistics
        total_jobs = len(results)
        fraudulent_jobs = sum(1 for r in results if r['is_fraudulent'])
        fraud_rate = fraudulent_jobs / total_jobs if total_jobs > 0 else 0
        high_risk_jobs = sum(1 for r in results if r['risk_level'] in ['HIGH', 'VERY HIGH'])
        
        self.stdout.write(f'\nDataset Analysis:')
        self.stdout.write(f'  Total jobs analyzed: {total_jobs}')
        self.stdout.write(f'  Fraudulent jobs: {fraudulent_jobs}')
        self.stdout.write(f'  Fraud rate: {fraud_rate:.1%}')
        self.stdout.write(f'  High-risk jobs: {high_risk_jobs}')
        self.stdout.write(f'  Legitimate jobs: {total_jobs - fraudulent_jobs}')
        
        # Show fraudulent examples
        fraud_examples = [r for r in results if r['is_fraudulent']][:3]
        if fraud_examples:
            self.stdout.write(
                self.style.ERROR('\n🚨 Fraudulent Jobs Detected:')
            )
            for i, job in enumerate(fraud_examples, 1):
                self.stdout.write(f'{i}. {job["title"][:50]}...')
                self.stdout.write(f'   Company: {job["company_name"]}')
                self.stdout.write(f'   Confidence: {job["confidence_score"]:.1%}')
                self.stdout.write(f'   Risk Factors: {", ".join(job["risk_factors"][:2])}')
        
        # Show legitimate examples
        legit_examples = [r for r in results if not r['is_fraudulent']][:2]
        if legit_examples:
            self.stdout.write(
                self.style.SUCCESS('\n✅ Legitimate Jobs:')
            )
            for i, job in enumerate(legit_examples, 1):
                self.stdout.write(f'{i}. {job["title"][:50]}...')
                self.stdout.write(f'   Company: {job["company_name"]}')
                self.stdout.write(f'   Confidence: {job["confidence_score"]:.1%}')
        
        self.stdout.write(
            self.style.SUCCESS('\n🎉 Real-time fraud detection completed!')
        )