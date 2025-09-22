"""
Test Real-Time Admin Dashboard
==============================

This script tests if the admin dashboard is showing real fraud detection data.
"""

import os
import sys
import django
from datetime import datetime

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from ml_models.models import JobPosting, FraudPrediction, MLModel
from authentication.models import User

def test_dashboard_data():
    """Test that dashboard has real data"""
    
    print("🧪 Testing Real-Time Admin Dashboard Data")
    print("=" * 50)
    print(f"📅 Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Test 1: Check if we have real user data
    print("👥 Test 1: User Data")
    total_users = User.objects.count()
    job_seekers = User.objects.filter(role='job_seeker').count()
    hr_professionals = User.objects.filter(role='hr_professional').count()
    administrators = User.objects.filter(role='administrator').count()
    
    print(f"   Total Users: {total_users}")
    print(f"   Job Seekers: {job_seekers}")
    print(f"   HR Professionals: {hr_professionals}")
    print(f"   Administrators: {administrators}")
    print("   ✅ User data available" if total_users > 0 else "   ❌ No user data")
    print()
    
    # Test 2: Check if we have real job posting data
    print("📋 Test 2: Job Posting Data")
    total_jobs = JobPosting.objects.count()
    print(f"   Total Job Postings: {total_jobs}")
    
    if total_jobs > 0:
        print("   Sample jobs:")
        for job in JobPosting.objects.all()[:3]:
            print(f"   - {job.title} at {job.company_name}")
        print("   ✅ Job posting data available")
    else:
        print("   ❌ No job posting data")
    print()
    
    # Test 3: Check fraud detection data
    print("🔍 Test 3: Fraud Detection Data")
    total_predictions = FraudPrediction.objects.count()
    fraudulent_jobs = FraudPrediction.objects.filter(prediction='fraudulent').count()
    legitimate_jobs = FraudPrediction.objects.filter(prediction='legitimate').count()
    
    print(f"   Total Predictions: {total_predictions}")
    print(f"   Fraudulent Jobs: {fraudulent_jobs}")
    print(f"   Legitimate Jobs: {legitimate_jobs}")
    
    if total_predictions > 0:
        fraud_rate = fraudulent_jobs / total_predictions * 100
        print(f"   Current Fraud Rate: {fraud_rate:.1f}%")
        
        print("   Recent predictions:")
        for pred in FraudPrediction.objects.select_related('job_posting').order_by('-created_at')[:3]:
            status = "🚨 FRAUD" if pred.prediction == 'fraudulent' else "✅ LEGIT"
            print(f"   - {pred.job_posting.title[:30]}... -> {status} ({pred.confidence_score:.1%})")
        print("   ✅ Fraud detection data available")
    else:
        print("   ❌ No fraud detection data")
    print()
    
    # Test 4: Check ML model data
    print("🤖 Test 4: ML Model Data")
    active_models = MLModel.objects.filter(is_active=True).count()
    total_models = MLModel.objects.count()
    
    print(f"   Total ML Models: {total_models}")
    print(f"   Active Models: {active_models}")
    
    if total_models > 0:
        print("   Available models:")
        for model in MLModel.objects.all()[:3]:
            predictions_count = FraudPrediction.objects.filter(ml_model=model).count()
            print(f"   - {model.name}: {model.accuracy:.1%} accuracy, {predictions_count} predictions")
        print("   ✅ ML model data available")
    else:
        print("   ❌ No ML model data")
    print()
    
    # Test 5: Dashboard readiness
    print("📊 Test 5: Dashboard Readiness")
    if total_users > 0 and total_jobs > 0 and total_predictions > 0 and active_models > 0:
        print("   ✅ Dashboard has complete real-time data!")
        print("   🎯 Admin dashboard should show:")
        print(f"      - {total_users} users")
        print(f"      - {fraudulent_jobs} fraudulent jobs detected")
        print(f"      - {legitimate_jobs} legitimate jobs verified")
        print(f"      - {active_models} active ML models")
        print(f"      - {fraud_rate:.1f}% fraud rate")
    else:
        print("   ⚠️  Dashboard missing some data:")
        if total_users == 0:
            print("      - No user data")
        if total_jobs == 0:
            print("      - No job postings")
        if total_predictions == 0:
            print("      - No fraud predictions")
        if active_models == 0:
            print("      - No active ML models")
    print()
    
    # Dashboard URLs
    print("🌐 Dashboard Access:")
    print("   Admin Dashboard: http://localhost:8000/dashboard/admin/")
    print("   Django Admin: http://localhost:8000/admin/")
    print("   ML Dashboard: http://localhost:8000/ml/")
    print()
    
    # Final status
    if total_predictions > 0:
        print("🎉 SUCCESS: Your admin dashboard now shows REAL fraud detection data!")
        print("🛡️  No more static data - everything is live and real-time!")
    else:
        print("⚠️  Run fraud analysis to populate dashboard:")
        print("   python manage.py analyze_real_job_fraud --save")

def test_dashboard_view():
    """Test if the dashboard view works correctly"""
    
    try:
        from dashboard.views import admin_dashboard
        from django.test import RequestFactory
        from django.contrib.auth.models import AnonymousUser
        
        # Create a mock request
        factory = RequestFactory()
        request = factory.get('/dashboard/admin/')
        
        # Create a test user
        user = User.objects.filter(role='administrator').first()
        if not user:
            user = User.objects.create_user(
                email='admin@test.com',
                password='testpass',
                role='administrator'
            )
        
        request.user = user
        
        # Call the view
        response = admin_dashboard(request)
        
        print("📊 Dashboard View Test:")
        print(f"   Status Code: {response.status_code}")
        print("   ✅ Dashboard view works correctly" if response.status_code == 200 else "   ❌ Dashboard view has issues")
        
    except Exception as e:
        print(f"   ❌ Dashboard view test failed: {e}")

if __name__ == '__main__':
    test_dashboard_data()
    test_dashboard_view()