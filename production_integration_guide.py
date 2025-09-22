#!/usr/bin/env python
"""
PRODUCTION INTEGRATION: How to use ML with your REAL Django data
================================================================

This shows how to replace sample data with actual job postings from your database
and integrate ML predictions into your Django web application.
"""

import os
import sys
import django
import pandas as pd
import numpy as np

# Setup Django (if running standalone)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

# Now we can import Django models
from main_app.models import JobPosting

print("=" * 60)
print("PRODUCTION ML INTEGRATION GUIDE")
print("=" * 60)

print("\nStep 1: EXTRACT REAL DATA FROM YOUR DATABASE")
print("-" * 50)

def create_training_dataset_from_database():
    """
    Extract real job postings from your Django database
    and prepare them for ML training
    """
    
    # Get all job postings from your database
    job_postings = JobPosting.objects.all()
    
    print(f"Found {job_postings.count()} job postings in database")
    
    # Convert to list of dictionaries
    training_data = []
    
    for job in job_postings:
        # Extract relevant fields
        job_data = {
            'id': job.id,
            'title': job.title or '',
            'description': job.description or '',
            'company_name': job.company_name or '',
            'location': job.location or '',
            'salary_min': job.salary_min or 0,
            'salary_max': job.salary_max or 0,
            'requirements': job.requirements or '',
            'benefits': job.benefits or '',
            'contact_email': job.contact_email or '',
            'employment_type': job.employment_type or '',
            'experience_level': job.experience_level or '',
            'remote_work': job.remote_work,
            'posted_date': job.posted_date,
            
            # This is what we need to add - fraud labels
            # For now, we'll use None (unlabeled)
            'is_fraudulent': None  # This needs to be manually labeled!
        }
        
        training_data.append(job_data)
    
    # Convert to DataFrame
    df = pd.DataFrame(training_data)
    
    # Save to CSV for manual labeling
    output_file = 'real_job_data_for_labeling.csv'
    df.to_csv(output_file, index=False)
    
    print(f"✅ Exported {len(df)} job postings to '{output_file}'")
    print("📝 Next step: Manually add 'is_fraudulent' labels (0=legitimate, 1=fraudulent)")
    
    return df

print("\nStep 2: MANUAL LABELING PROCESS")
print("-" * 35)

labeling_instructions = """
To create training data, you need to manually label jobs as fraudulent or legitimate:

1. Open 'real_job_data_for_labeling.csv' in Excel or Google Sheets

2. Add 'is_fraudulent' column with values:
   - 0 = Legitimate job (real company, reasonable salary, proper description)
   - 1 = Fraudulent job (scam, unrealistic promises, requests money/info)

3. Look for fraud indicators:
   ❌ Requests upfront payment or fees
   ❌ Promises unrealistic income (like $5000/week for easy work)
   ❌ Poor grammar, excessive caps, lots of exclamation marks
   ❌ Vague job descriptions
   ❌ Suspicious email addresses (free email providers for companies)
   ❌ No company website or verifiable information
   ❌ "Too good to be true" benefits

4. Start with at least 500 labeled examples (mix of fraud/legitimate)

5. Save as 'labeled_training_data.csv'
"""

print(labeling_instructions)

print("\nStep 3: TRAIN MODEL WITH REAL DATA")
print("-" * 40)

train_with_real_data_code = '''
# After you have labeled data, train the model like this:

from ml_models.ml_trainer import JobFraudMLTrainer
from ml_models.dataset_manager import JobFraudDatasetManager

# Load your labeled data
df = pd.read_csv('labeled_training_data.csv')

# Initialize ML components
dataset_manager = JobFraudDatasetManager()
trainer = JobFraudMLTrainer()

# Extract features from your real data
X, y = dataset_manager.extract_features(df)

# Train models
results = trainer.train_all_models(X, y)

print("Training completed!")
for model_name, metrics in results.items():
    print(f"{model_name}: F1={metrics['f1']:.3f}, Accuracy={metrics['accuracy']:.3f}")
'''

print(train_with_real_data_code)

print("\nStep 4: INTEGRATE WITH DJANGO VIEWS")
print("-" * 40)

django_integration_code = '''
# In your Django views.py, replace rule-based detection with ML:

from ml_models.real_time_predictor import RealTimeFraudPredictor

def analyze_job_posting(request, job_id):
    """Analyze job posting using ML instead of rules"""
    
    job = get_object_or_404(JobPosting, id=job_id)
    
    # Initialize ML predictor
    predictor = RealTimeFraudPredictor()
    
    # Prepare job data for ML analysis
    job_data = {
        'title': job.title,
        'description': job.description,
        'company_name': job.company_name,
        'location': job.location,
        'salary_min': job.salary_min,
        'salary_max': job.salary_max,
        'requirements': job.requirements,
        'benefits': job.benefits,
        'employment_type': job.employment_type,
        'experience_level': job.experience_level,
        'contact_email': job.contact_email,
        'contact_phone': job.contact_phone,
        'remote_work': job.remote_work,
    }
    
    # Get ML prediction
    ml_result = predictor.predict_fraud(job_data)
    
    # Prepare context for template
    context = {
        'job': job,
        'is_fraudulent': ml_result['is_fraudulent'],
        'fraud_probability': ml_result['fraud_probability'],
        'confidence_score': ml_result['confidence_score'],
        'risk_factors': ml_result['explanation']['risk_factors'],
        'model_predictions': ml_result['model_predictions'],
        'analysis_type': 'ML-based prediction'
    }
    
    return render(request, 'analysis_result.html', context)
'''

print(django_integration_code)

print("\nStep 5: CONTINUOUS LEARNING")
print("-" * 30)

continuous_learning_code = '''
# Set up automatic model retraining

def retrain_models_with_new_data():
    """Retrain ML models when new labeled data is available"""
    
    # Get all labeled job postings
    labeled_jobs = JobPosting.objects.exclude(is_fraudulent__isnull=True)
    
    if labeled_jobs.count() >= 100:  # Minimum data for retraining
        
        # Convert to DataFrame
        data = []
        for job in labeled_jobs:
            data.append({
                'title': job.title,
                'description': job.description,
                # ... other fields
                'is_fraudulent': job.is_fraudulent
            })
        
        df = pd.DataFrame(data)
        
        # Retrain models
        trainer = JobFraudMLTrainer()
        dataset_manager = JobFraudDatasetManager()
        
        X, y = dataset_manager.extract_features(df)
        results = trainer.train_all_models(X, y)
        
        print(f"Models retrained with {len(df)} examples")
        return results
    
    else:
        print(f"Need more labeled data. Current: {labeled_jobs.count()}, Required: 100+")
        return None

# Run this periodically (daily/weekly) via Django management command
'''

print(continuous_learning_code)

print("\n" + "=" * 60)
print("WHAT YOU NEED TO DO NEXT")
print("=" * 60)

next_steps = """
FOR IMMEDIATE TESTING (with sample data):
1. ✅ ML system is already working with demo data
2. ✅ You can test predictions right now
3. ✅ Integration code is ready

FOR PRODUCTION (with real data):
1. 📊 Extract job postings from your database
2. 🏷️  Manually label 500-1000 as fraudulent/legitimate  
3. 🤖 Train models with your real data
4. 🔌 Replace rule-based detection with ML predictions
5. 📈 Monitor performance and retrain periodically

QUICK START:
- Run the current system with demo data to see how it works
- Start collecting real fraud labels from user reports
- Gradually build your training dataset
- Switch to ML when you have enough labeled data

The system is READY TO USE right now with demo data!
You can start integrating and testing immediately.
"""

print(next_steps)

def main():
    """
    Main function to demonstrate database integration
    """
    
    try:
        print("\n🔍 Checking your current database...")
        
        # Try to get job postings from database
        job_count = JobPosting.objects.count()
        print(f"Found {job_count} job postings in your database")
        
        if job_count > 0:
            print("\n✅ Your database has job postings!")
            print("Next step: Run create_training_dataset_from_database() to export for labeling")
            
            # Show sample job
            sample_job = JobPosting.objects.first()
            print(f"\nSample job: '{sample_job.title}' by {sample_job.company_name}")
            
        else:
            print("\n📝 Your database is empty or not accessible")
            print("You can still test the ML system with demo data!")
            
    except Exception as e:
        print(f"\n⚠️  Database connection issue: {e}")
        print("You can still test the ML system with demo data!")
        print("Make sure Django settings are configured properly for database access")

if __name__ == '__main__':
    main()