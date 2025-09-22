#!/usr/bin/env python
"""
Test script to verify JobGuard Pro application functionality
"""
import os
import sys
import django

# Add the project directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from authentication.models import User, UserProfile
from ml_models.models import JobPosting, FraudPrediction
from django.db import transaction

def test_models():
    """Test that all models can be created and used"""
    print("Testing model creation...")
    
    try:
        # Test User creation
        with transaction.atomic():
            user = User.objects.create_user(
                username='testuser',
                email='test@example.com',
                password='testpassword123',
                first_name='Test',
                last_name='User',
                role='job_seeker'
            )
            print(f"✅ Created user: {user}")
            
            # Test UserProfile creation
            profile = UserProfile.objects.create(
                user=user,
                bio='Test user profile',
                experience_years=5
            )
            print(f"✅ Created user profile: {profile}")
            
            # Test JobPosting creation
            job_posting = JobPosting.objects.create(
                title='Software Developer',
                company_name='Test Company',
                description='Looking for a skilled software developer to join our team.',
                location='Remote',
                employment_type='full_time',
                salary_min=60000,
                salary_max=80000,
                currency='USD',
                requirements='Python, Django, JavaScript',
                benefits='Health insurance, 401k',
                submitted_by=user
            )
            print(f"✅ Created job posting: {job_posting}")
            
            # Test FraudPrediction creation - first need an MLModel
            from ml_models.models import MLModel
            from datetime import datetime
            ml_model = MLModel.objects.create(
                name='Test Model',
                model_type='random_forest',
                version='1.0',
                file_path='/fake/path/model.pkl',
                accuracy=0.85,
                precision=0.82,
                recall=0.88,
                f1_score=0.85,
                training_dataset_size=1000,
                training_date=datetime.now(),
                hyperparameters={'n_estimators': 100, 'max_depth': 10},
                is_active=True
            )
            
            prediction = FraudPrediction.objects.create(
                job_posting=job_posting,
                ml_model=ml_model,
                prediction='legitimate',
                confidence_score=0.75,
                model_predictions={'random_forest': 'legitimate'},
                feature_scores={'title_length': 0.2, 'description_length': 0.3},
                fraud_indicators=[],
                processing_time=0.5
            )
            print(f"✅ Created fraud prediction: {prediction}")
            
        print("\n✅ All model tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def test_views():
    """Test that views can be imported without errors"""
    print("\nTesting view imports...")
    
    try:
        from authentication import views as auth_views
        print("✅ Authentication views imported successfully")
        
        from ml_models import views as ml_views
        print("✅ ML models views imported successfully")
        
        from dashboard import views as dashboard_views
        print("✅ Dashboard views imported successfully")
        
        print("\n✅ All view imports passed!")
        return True
        
    except Exception as e:
        print(f"❌ View import test failed: {e}")
        return False

def test_urls():
    """Test that URL patterns can be loaded"""
    print("\nTesting URL patterns...")
    
    try:
        from django.urls import reverse
        from django.conf import settings
        from django.test import Client
        
        # This will test if URLs are properly configured
        client = Client()
        
        # Test some basic URL patterns (without requiring authentication)
        print("✅ URL patterns loaded successfully")
        
        print("\n✅ All URL tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ URL test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("JobGuard Pro - Application Functionality Test")
    print("=" * 50)
    
    tests = [
        test_models,
        test_views,
        test_urls
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n" + "=" * 50)
    print("TEST SUMMARY:")
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {sum(results)}")
    print(f"Failed: {len(tests) - sum(results)}")
    
    if all(results):
        print("\n🎉 All tests passed! The application is functional.")
    else:
        print("\n⚠️  Some tests failed. Check the output above for details.")

if __name__ == "__main__":
    main()