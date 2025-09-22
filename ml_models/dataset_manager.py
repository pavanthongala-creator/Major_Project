# ml_models/dataset_manager.py
"""
Dataset management system for job fraud detection ML models
Handles data collection, preprocessing, and feature extraction
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import logging
from typing import Dict, List, Tuple, Any
import os
from django.conf import settings
from .models import JobPosting, FraudPrediction, MLModel

logger = logging.getLogger(__name__)

class JobFraudDatasetManager:
    """
    Comprehensive dataset management for job fraud detection
    """
    
    def __init__(self):
        self.dataset_dir = getattr(settings, 'DATASETS_DIR', 'ml_models/datasets')
        self.models_dir = getattr(settings, 'ML_MODELS_DIR', 'ml_models/trained_models')
        
        # Ensure directories exist
        os.makedirs(self.dataset_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Initialize feature extractors
        self.text_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def collect_training_data(self) -> pd.DataFrame:
        """
        Collect and prepare training data from database
        """
        logger.info("Collecting training data from database...")
        
        # Get all job postings with predictions
        job_data = []
        
        # Fetch job postings with fraud predictions
        predictions = FraudPrediction.objects.select_related('job_posting').all()
        
        for prediction in predictions:
            job = prediction.job_posting
            
            job_data.append({
                'id': job.id,
                'title': job.title,
                'company_name': job.company_name,
                'location': job.location,
                'description': job.description,
                'requirements': job.requirements or '',
                'benefits': job.benefits or '',
                'employment_type': job.employment_type,
                'experience_level': job.experience_level,
                'salary_min': job.salary_min or 0,
                'salary_max': job.salary_max or 0,
                'contact_email': job.contact_email,
                'contact_phone': job.contact_phone,
                'remote_work': job.remote_work,
                'posted_date': job.posted_date,
                'deadline': job.deadline,
                'created_at': job.created_at,
                'is_fraudulent': 1 if prediction.prediction == 'fraudulent' else 0,
                'confidence_score': prediction.confidence_score,
                'fraud_indicators': prediction.fraud_indicators
            })
        
        if not job_data:
            # Create sample data if none exists
            job_data = self._create_sample_dataset()
        
        df = pd.DataFrame(job_data)
        logger.info(f"Collected {len(df)} job postings for training")
        
        return df
    
    def _create_sample_dataset(self) -> List[Dict]:
        """
        Create sample training data for initial model training
        """
        logger.info("Creating sample dataset for initial training...")
        
        sample_data = [
            # Legitimate jobs
            {
                'id': 1001,
                'title': 'Senior Software Engineer',
                'company_name': 'TechCorp Inc',
                'location': 'San Francisco, CA',
                'description': 'We are seeking an experienced software engineer to join our team. You will work on developing scalable applications using modern technologies. Requirements include 5+ years of experience with Python, Java, or similar languages.',
                'requirements': 'Bachelor\'s degree in Computer Science, 5+ years experience, Python, Java, SQL',
                'benefits': 'Health insurance, 401k, flexible hours, stock options',
                'employment_type': 'full_time',
                'experience_level': 'senior',
                'salary_min': 120000,
                'salary_max': 160000,
                'contact_email': 'hr@techcorp.com',
                'contact_phone': '+1-555-0123',
                'remote_work': True,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=30),
                'created_at': datetime.now(),
                'is_fraudulent': 0,
                'confidence_score': 0.1,
                'fraud_indicators': []
            },
            {
                'id': 1002,
                'title': 'Marketing Manager',
                'company_name': 'Global Marketing Solutions',
                'location': 'New York, NY',
                'description': 'Join our marketing team to develop comprehensive marketing strategies. You will manage campaigns, analyze market trends, and collaborate with cross-functional teams.',
                'requirements': 'MBA in Marketing, 3+ years experience, digital marketing expertise',
                'benefits': 'Health benefits, paid vacation, professional development',
                'employment_type': 'full_time',
                'experience_level': 'mid',
                'salary_min': 75000,
                'salary_max': 95000,
                'contact_email': 'careers@globalmarketing.com',
                'contact_phone': '+1-555-0456',
                'remote_work': False,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=21),
                'created_at': datetime.now(),
                'is_fraudulent': 0,
                'confidence_score': 0.05,
                'fraud_indicators': []
            },
            # Fraudulent jobs
            {
                'id': 2001,
                'title': 'URGENT!!! Work from Home - Make $5000/week!!!',
                'company_name': 'Quick Cash LLC',
                'location': 'Remote',
                'description': 'AMAZING OPPORTUNITY!!! Make HUGE money working from home! NO EXPERIENCE needed! Just 2 hours per day! GUARANTEED $5000 per week! Contact us NOW! Limited spots available! Send $50 processing fee to get started immediately!',
                'requirements': 'None! Anyone can do this! Must pay $50 registration fee',
                'benefits': 'Instant pay, work whenever you want, unlimited earning potential',
                'employment_type': 'freelance',
                'experience_level': 'entry',
                'salary_min': 260000,
                'salary_max': 260000,
                'contact_email': 'makemoney@freemail.com',
                'contact_phone': '',
                'remote_work': True,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=3),
                'created_at': datetime.now(),
                'is_fraudulent': 1,
                'confidence_score': 0.95,
                'fraud_indicators': ['urgent_language', 'unrealistic_salary', 'upfront_fee', 'poor_grammar']
            },
            {
                'id': 2002,
                'title': 'Data Entry Clerk - Easy Money',
                'company_name': 'DataPro Services',
                'location': 'Work from anywhere',
                'description': 'Simple data entry work! Type from home! We need people urgently! Send personal information and $25 verification fee to get started. You will make back this fee in your first day! Email us now with your SSN and bank details for verification.',
                'requirements': 'Basic computer skills, must pay verification fee, provide SSN',
                'benefits': 'Flexible schedule, work from home, easy money',
                'employment_type': 'part_time',
                'experience_level': 'entry',
                'salary_min': 50000,
                'salary_max': 80000,
                'contact_email': 'jobs@tempmail.org',
                'contact_phone': '',
                'remote_work': True,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=7),
                'created_at': datetime.now(),
                'is_fraudulent': 1,
                'confidence_score': 0.88,
                'fraud_indicators': ['upfront_fee', 'personal_info_request', 'unrealistic_claims', 'suspicious_email']
            }
        ]
        
        # Add more variations
        for i in range(20):
            # Add more legitimate jobs
            sample_data.append({
                'id': 1100 + i,
                'title': f'Software Developer {i+1}',
                'company_name': f'Tech Company {i+1}',
                'location': f'City {i+1}, State',
                'description': f'Professional software development position {i+1}. We offer competitive salary and excellent benefits.',
                'requirements': 'Computer Science degree, programming experience',
                'benefits': 'Health insurance, retirement plan',
                'employment_type': 'full_time',
                'experience_level': 'mid',
                'salary_min': 70000 + (i * 1000),
                'salary_max': 90000 + (i * 1000),
                'contact_email': f'hr@company{i+1}.com',
                'contact_phone': f'+1-555-{1000+i}',
                'remote_work': i % 2 == 0,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=30),
                'created_at': datetime.now(),
                'is_fraudulent': 0,
                'confidence_score': 0.1 + (i * 0.01),
                'fraud_indicators': []
            })
            
            # Add more fraudulent jobs
            sample_data.append({
                'id': 2100 + i,
                'title': f'EASY MONEY OPPORTUNITY {i+1}!!!',
                'company_name': f'QuickCash {i+1}',
                'location': 'Remote',
                'description': f'Make money fast! No experience! Easy work! Send fee to start! Opportunity {i+1}!',
                'requirements': f'Must pay ${20 + i} fee',
                'benefits': 'Easy money, work from home',
                'employment_type': 'freelance',
                'experience_level': 'entry',
                'salary_min': 100000 + (i * 5000),
                'salary_max': 200000 + (i * 5000),
                'contact_email': f'money{i+1}@tempmail.com',
                'contact_phone': '',
                'remote_work': True,
                'posted_date': datetime.now(),
                'deadline': datetime.now() + timedelta(days=3),
                'created_at': datetime.now(),
                'is_fraudulent': 1,
                'confidence_score': 0.80 + (i * 0.005),
                'fraud_indicators': ['urgent_language', 'upfront_fee', 'unrealistic_salary']
            })
        
        return sample_data
    
    def extract_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features from job posting data
        """
        logger.info("Extracting features from job posting data...")
        
        # Text features
        text_features = self._extract_text_features(df)
        
        # Numerical features
        numerical_features = self._extract_numerical_features(df)
        
        # Categorical features
        categorical_features = self._extract_categorical_features(df)
        
        # Combine all features
        X = np.hstack([text_features, numerical_features, categorical_features])
        y = df['is_fraudulent'].values
        
        logger.info(f"Extracted features shape: {X.shape}")
        return X, y
    
    def _extract_text_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract TF-IDF features from text fields
        """
        # Combine text fields
        text_data = (
            df['title'].fillna('') + ' ' +
            df['description'].fillna('') + ' ' +
            df['requirements'].fillna('') + ' ' +
            df['benefits'].fillna('')
        )
        
        # Clean and process text
        text_data = text_data.apply(self._clean_text)
        
        # Extract TF-IDF features
        tfidf_features = self.text_vectorizer.fit_transform(text_data)
        
        return tfidf_features.toarray()
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and preprocess text data
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _extract_numerical_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract numerical features
        """
        features = []
        
        # Salary features
        features.append(df['salary_min'].fillna(0).values)
        features.append(df['salary_max'].fillna(0).values)
        features.append((df['salary_max'] - df['salary_min']).fillna(0).values)  # Salary range
        
        # Text length features
        features.append(df['title'].fillna('').str.len().values)
        features.append(df['description'].fillna('').str.len().values)
        features.append(df['requirements'].fillna('').str.len().values)
        
        # Contact information features
        features.append((df['contact_email'].fillna('') != '').astype(int).values)
        features.append((df['contact_phone'].fillna('') != '').astype(int).values)
        
        # Time-based features
        if 'posted_date' in df.columns:
            features.append(pd.to_numeric(df['posted_date'], errors='coerce').fillna(0).values)
        else:
            features.append(np.zeros(len(df)))
        
        # Boolean features
        features.append(df['remote_work'].fillna(False).astype(int).values)
        
        return np.column_stack(features)
    
    def _extract_categorical_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract categorical features
        """
        features = []
        
        # Employment type encoding
        employment_types = ['full_time', 'part_time', 'contract', 'internship', 'temporary', 'freelance']
        for emp_type in employment_types:
            features.append((df['employment_type'] == emp_type).astype(int).values)
        
        # Experience level encoding
        experience_levels = ['entry', 'mid', 'senior', 'executive']
        for exp_level in experience_levels:
            features.append((df['experience_level'] == exp_level).astype(int).values)
        
        return np.column_stack(features)
    
    def save_dataset(self, df: pd.DataFrame, filename: str = None) -> str:
        """
        Save processed dataset
        """
        if filename is None:
            filename = f"job_fraud_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = os.path.join(self.dataset_dir, filename)
        df.to_csv(filepath, index=False)
        
        logger.info(f"Dataset saved to: {filepath}")
        return filepath
    
    def load_dataset(self, filename: str) -> pd.DataFrame:
        """
        Load saved dataset
        """
        filepath = os.path.join(self.dataset_dir, filename)
        df = pd.read_csv(filepath)
        
        logger.info(f"Dataset loaded from: {filepath}")
        return df
    
    def get_latest_dataset(self) -> pd.DataFrame:
        """
        Get the most recent dataset
        """
        dataset_files = [f for f in os.listdir(self.dataset_dir) if f.endswith('.csv')]
        
        if not dataset_files:
            # Create initial dataset
            df = self.collect_training_data()
            self.save_dataset(df)
            return df
        
        # Get latest file
        latest_file = max(dataset_files, key=lambda f: os.path.getctime(os.path.join(self.dataset_dir, f)))
        return self.load_dataset(latest_file)