#!/usr/bin/env python
"""
JobGuard Pro - Feature Demonstration Script
Shows key functionality of the application
"""
import os
import sys
import django
from datetime import datetime

# Set up Django
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from authentication.models import User, UserProfile
from ml_models.models import JobPosting, FraudPrediction, MLModel
from django.db import transaction

def create_sample_data():
    """Create sample data to demonstrate functionality"""
    print("🔧 Creating sample data...")
    
    try:
        with transaction.atomic():
            # Create sample users
            admin_user = User.objects.create_user(
                username='admin',
                email='admin@jobguard.com',
                password='admin123',
                first_name='System',
                last_name='Administrator',
                role='administrator'
            )
            
            hr_user = User.objects.create_user(
                username='hr_manager',
                email='hr@techcorp.com',
                password='hr123',
                first_name='Sarah',
                last_name='Johnson',
                role='hr_professional',
                company_name='TechCorp Inc.'
            )
            
            job_seeker = User.objects.create_user(
                username='job_seeker',
                email='john@example.com',
                password='seeker123',
                first_name='John',
                last_name='Smith',
                role='job_seeker'
            )
            
            # Create user profiles
            UserProfile.objects.create(
                user=job_seeker,
                bio='Experienced software developer looking for new opportunities',
                experience_years=5,
                skills=['Python', 'Django', 'JavaScript', 'React']
            )
            
            # Create sample ML model
            ml_model = MLModel.objects.create(
                name='JobGuard Random Forest v1.0',
                model_type='random_forest',
                version='1.0',
                file_path='/models/random_forest_v1.pkl',
                accuracy=0.87,
                precision=0.85,
                recall=0.89,
                f1_score=0.87,
                training_dataset_size=5000,
                training_date=datetime.now(),
                hyperparameters={
                    'n_estimators': 100,
                    'max_depth': 15,
                    'min_samples_split': 5
                },
                is_active=True,
                is_production=True
            )
            
            # Create legitimate job posting
            legitimate_job = JobPosting.objects.create(
                title='Senior Python Developer',
                company_name='TechCorp Inc.',
                description='''
                We are seeking a Senior Python Developer to join our growing development team.
                You will be responsible for developing high-quality software solutions using Python,
                Django, and modern web technologies. 
                
                Responsibilities:
                - Develop and maintain web applications using Python/Django
                - Collaborate with cross-functional teams
                - Write clean, maintainable code
                - Participate in code reviews
                
                Requirements:
                - 5+ years of Python development experience
                - Strong knowledge of Django framework
                - Experience with PostgreSQL
                - Familiarity with cloud platforms (AWS/Azure)
                ''',
                location='San Francisco, CA',
                employment_type='full_time',
                salary_min=120000,
                salary_max=160000,
                currency='USD',
                requirements='Python, Django, PostgreSQL, AWS',
                benefits='Health insurance, 401k, flexible hours, remote work options',
                skills_required=['Python', 'Django', 'PostgreSQL', 'AWS'],
                remote_work=True,
                submitted_by=hr_user
            )
            
            # Create suspicious job posting
            suspicious_job = JobPosting.objects.create(
                title='Work From Home - Make $5000/Week Easy Money!',
                company_name='QuickCash',
                description='''
                URGENT! Make money fast from home! No experience needed!
                Earn $5000 per week working just 2 hours a day!
                This amazing opportunity won't last long!
                Contact us immediately for this limited time offer!
                No qualifications required - anyone can do this!
                ''',
                location='Anywhere',
                employment_type='part_time',
                requirements='None',
                benefits='High pay, flexible schedule',
                submitted_by=hr_user
            )
            
            # Create predictions
            legitimate_prediction = FraudPrediction.objects.create(
                job_posting=legitimate_job,
                ml_model=ml_model,
                prediction='legitimate',
                confidence_score=0.92,
                model_predictions={
                    'random_forest': 'legitimate',
                    'svm': 'legitimate',
                    'logistic_regression': 'legitimate',
                    'naive_bayes': 'legitimate'
                },
                feature_scores={
                    'title_quality': 0.8,
                    'description_length': 0.9,
                    'company_reputation': 0.85,
                    'salary_reasonableness': 0.9
                },
                fraud_indicators=[],
                processing_time=0.23
            )
            
            fraudulent_prediction = FraudPrediction.objects.create(
                job_posting=suspicious_job,
                ml_model=ml_model,
                prediction='fraudulent',
                confidence_score=0.95,
                model_predictions={
                    'random_forest': 'fraudulent',
                    'svm': 'fraudulent',
                    'logistic_regression': 'fraudulent',
                    'naive_bayes': 'suspicious'
                },
                feature_scores={
                    'suspicious_keywords': 0.95,
                    'unrealistic_salary': 0.9,
                    'urgency_language': 0.85,
                    'vague_requirements': 0.8
                },
                fraud_indicators=[
                    'Contains money-making promises',
                    'Uses urgency language',
                    'Unrealistic salary claims',
                    'No specific requirements listed',
                    'Suspicious company name'
                ],
                processing_time=0.18
            )
            
            legitimate_job.is_analyzed = True
            suspicious_job.is_analyzed = True
            legitimate_job.save()
            suspicious_job.save()
            
        print("✅ Sample data created successfully!")
        return admin_user, hr_user, job_seeker, legitimate_job, suspicious_job
        
    except Exception as e:
        print(f"❌ Error creating sample data: {e}")
        return None

def demonstrate_features():
    """Demonstrate key features of the application"""
    print("\n🚀 JobGuard Pro - Feature Demonstration")
    print("=" * 50)
    
    # Create sample data
    result = create_sample_data()
    if not result:
        return
    
    admin_user, hr_user, job_seeker, legitimate_job, suspicious_job = result
    
    # Show users
    print(f"\n👥 Users Created:")
    for user in User.objects.all():
        print(f"   • {user.first_name} {user.last_name} ({user.get_role_display()}) - {user.email}")
    
    # Show job postings
    print(f"\n💼 Job Postings:")
    for job in JobPosting.objects.all():
        prediction = FraudPrediction.objects.filter(job_posting=job).first()
        status = f"{prediction.prediction} ({prediction.confidence_score:.1%})" if prediction else "Not analyzed"
        print(f"   • {job.title} at {job.company_name} - {status}")
    
    # Show fraud detection results
    print(f"\n🔍 Fraud Detection Results:")
    for prediction in FraudPrediction.objects.all():
        print(f"\n   📊 {prediction.job_posting.title}:")
        print(f"      Prediction: {prediction.prediction.upper()}")
        print(f"      Confidence: {prediction.confidence_score:.1%}")
        print(f"      Risk Level: {prediction.risk_level}")
        if prediction.fraud_indicators:
            print(f"      Indicators: {', '.join(prediction.fraud_indicators[:3])}...")
    
    # Show statistics
    total_jobs = JobPosting.objects.count()
    analyzed_jobs = JobPosting.objects.filter(is_analyzed=True).count()
    fraudulent_jobs = FraudPrediction.objects.filter(prediction='fraudulent').count()
    
    print(f"\n📈 Statistics:")
    print(f"   • Total Job Postings: {total_jobs}")
    print(f"   • Analyzed Jobs: {analyzed_jobs}")
    print(f"   • Fraudulent Detected: {fraudulent_jobs}")
    print(f"   • Detection Rate: {(fraudulent_jobs/analyzed_jobs*100):.1f}%" if analyzed_jobs > 0 else "   • Detection Rate: 0%")
    
    print(f"\n🌐 Access the application at: http://127.0.0.1:8000/")
    print(f"   📝 Login credentials:")
    print(f"      Admin: admin@jobguard.com / admin123")
    print(f"      HR: hr@techcorp.com / hr123") 
    print(f"      Job Seeker: john@example.com / seeker123")
    
    print(f"\n🎯 Key Features Available:")
    print(f"   ✅ User registration and role-based authentication")
    print(f"   ✅ Job posting submission and management")
    print(f"   ✅ Real-time fraud detection analysis")
    print(f"   ✅ Batch job analysis capabilities")
    print(f"   ✅ Detailed fraud indicators and explanations")
    print(f"   ✅ Role-specific dashboards and interfaces")
    print(f"   ✅ API endpoints for external integration")
    print(f"   ✅ Comprehensive reporting system")

if __name__ == "__main__":
    demonstrate_features()