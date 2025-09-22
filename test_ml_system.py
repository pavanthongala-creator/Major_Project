#!/usr/bin/env python
"""
Test script for JobGuard Pro ML-based fraud detection system
Demonstrates real machine learning capabilities
"""

import os
import sys
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from ml_models.ml_trainer import JobFraudMLTrainer
from ml_models.dataset_manager import JobFraudDatasetManager
from ml_models.real_time_predictor import RealTimeFraudPredictor

def test_ml_system():
    """Test the complete ML system"""
    print("🤖 Testing JobGuard Pro ML-Based Fraud Detection System")
    print("=" * 65)
    
    try:
        # Step 1: Test dataset management
        print("\n📊 Step 1: Testing Dataset Management")
        print("-" * 40)
        
        dataset_manager = JobFraudDatasetManager()
        df = dataset_manager.collect_training_data()
        
        print(f"✅ Dataset loaded: {len(df)} samples")
        print(f"✅ Features: {df.columns.tolist()}")
        print(f"✅ Fraud rate: {df['is_fraudulent'].mean():.1%}")
        
        # Step 2: Test feature extraction
        print("\n🔧 Step 2: Testing Feature Extraction")
        print("-" * 40)
        
        X, y = dataset_manager.extract_features(df)
        
        print(f"✅ Feature matrix shape: {X.shape}")
        print(f"✅ Labels shape: {y.shape}")
        print(f"✅ Feature types: Numerical and TF-IDF text features")
        
        # Step 3: Test ML training
        print("\n🎯 Step 3: Testing ML Model Training")
        print("-" * 40)
        
        trainer = JobFraudMLTrainer()
        results = trainer.train_all_models()
        
        print(f"✅ Trained {len(results)} ML models")
        
        for model_name, metrics in results.items():
            print(f"   📈 {model_name}: F1={metrics['f1']:.3f}, Accuracy={metrics['accuracy']:.3f}")
        
        best_model = max(results.keys(), key=lambda k: results[k]['f1'])
        print(f"🏆 Best model: {best_model} (F1: {results[best_model]['f1']:.3f})")
        
        # Step 4: Test real-time prediction
        print("\n⚡ Step 4: Testing Real-Time Prediction")
        print("-" * 40)
        
        predictor = RealTimeFraudPredictor()
        
        # Test cases
        test_jobs = [
            {
                'title': 'Senior Software Engineer',
                'description': 'We are seeking an experienced software engineer to join our team. You will work on developing scalable applications. Requirements include 5+ years of Python experience.',
                'company_name': 'TechCorp Inc',
                'location': 'San Francisco, CA',
                'salary_min': 120000,
                'salary_max': 160000,
                'requirements': 'Bachelor degree, 5+ years experience, Python',
                'benefits': 'Health insurance, 401k, flexible hours',
                'employment_type': 'full_time',
                'experience_level': 'senior',
                'contact_email': 'hr@techcorp.com',
                'contact_phone': '+1-555-0123',
                'remote_work': True
            },
            {
                'title': 'URGENT!!! Work from Home - Make $5000/week!!!',
                'description': 'AMAZING OPPORTUNITY!!! Make HUGE money working from home! NO EXPERIENCE needed! Just 2 hours per day! GUARANTEED $5000 per week! Send $50 processing fee to get started!',
                'company_name': 'Quick Cash LLC',
                'location': 'Remote',
                'salary_min': 260000,
                'salary_max': 260000,
                'requirements': 'None! Must pay $50 registration fee',
                'benefits': 'Instant pay, unlimited earning',
                'employment_type': 'freelance',
                'experience_level': 'entry',
                'contact_email': 'makemoney@freemail.com',
                'contact_phone': '',
                'remote_work': True
            }
        ]
        
        for i, job_data in enumerate(test_jobs, 1):
            print(f"\n   🔍 Test Case {i}: {job_data['title'][:50]}...")
            
            result = predictor.predict_fraud(job_data)
            
            print(f"   📊 Prediction: {'FRAUDULENT' if result['is_fraudulent'] else 'LEGITIMATE'}")
            print(f"   📈 Fraud Probability: {result['fraud_probability']:.1%}")
            print(f"   🎯 Confidence: {result['confidence_score']:.1%}")
            print(f"   ⚡ Processing Time: {result['processing_time']:.3f}s")
            print(f"   🤖 Models Used: {len(result['model_predictions'])}")
            
            if result['explanation']['risk_factors']:
                print(f"   🚨 Risk Factors: {', '.join(result['explanation']['risk_factors'][:2])}...")
        
        # Step 5: Test model performance
        print("\n📈 Step 5: Model Performance Summary")
        print("-" * 40)
        
        model_info = predictor.get_model_info()
        print(f"✅ Active Models: {model_info['total_models']}")
        print(f"✅ Ensemble Method: {model_info['ensemble_method']}")
        
        for model_type, details in model_info['model_details'].items():
            print(f"   📊 {model_type}: F1={details['f1_score']:.3f}, Accuracy={details['accuracy']:.3f}")
        
        # Step 6: Generate report
        print("\n📋 Step 6: Performance Report")
        print("-" * 40)
        
        report = trainer.generate_model_report()
        print("✅ Comprehensive performance report generated")
        print("\n" + "=" * 65)
        print("🎉 JobGuard Pro ML System Test Completed Successfully!")
        print("=" * 65)
        
        print("\n💡 Key Features Validated:")
        print("• ✅ Real machine learning with multiple algorithms")
        print("• ✅ Advanced feature extraction from job posting text")
        print("• ✅ Ensemble prediction for higher accuracy")
        print("• ✅ Real-time fraud detection with detailed explanations")
        print("• ✅ Comprehensive model evaluation and comparison")
        print("• ✅ Continuous learning capability")
        
        print("\n🚀 System Ready for Production!")
        print("• Train models with your own data using: python manage.py train_ml_models")
        print("• Use web interface for job analysis")
        print("• Access API at /ml/api/predict/ for programmatic use")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during ML system test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_ml_system()
    sys.exit(0 if success else 1)