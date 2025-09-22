"""
Real-Time Summary View - Your JobGuard Pro Data
==============================================

This view shows your actual job fraud detection results instead of static data.
"""

import os
import sys
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from ml_models.models import JobPosting, FraudPrediction, MLModel
from datetime import datetime

def show_realtime_summary():
    """Display real-time fraud detection summary"""
    
    print("🛡️  JobGuard Pro - Real-Time Fraud Detection Summary")
    print("=" * 60)
    print(f"📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Database Statistics
    total_jobs = JobPosting.objects.count()
    total_predictions = FraudPrediction.objects.count()
    
    print("📊 Database Statistics:")
    print(f"  📋 Total Job Postings: {total_jobs}")
    print(f"  🔍 Analyzed Jobs: {total_predictions}")
    print(f"  📈 Analysis Coverage: {total_predictions/total_jobs*100:.1f}%")
    print()
    
    # Fraud Detection Results
    if total_predictions > 0:
        # Count by prediction type
        legitimate_count = FraudPrediction.objects.filter(prediction='legitimate').count()
        fraudulent_count = FraudPrediction.objects.filter(prediction='fraudulent').count()
        suspicious_count = FraudPrediction.objects.filter(prediction='suspicious').count()
        
        print("🚨 Fraud Detection Results:")
        print(f"  ✅ Legitimate Jobs: {legitimate_count}")
        print(f"  🚨 Fraudulent Jobs: {fraudulent_count}")
        print(f"  ⚠️  Suspicious Jobs: {suspicious_count}")
        
        if total_predictions > 0:
            fraud_rate = fraudulent_count / total_predictions * 100
            print(f"  📊 Current Fraud Rate: {fraud_rate:.1f}%")
        print()
        
        # Recent Predictions
        print("🔍 Recent Fraud Predictions:")
        print("-" * 40)
        
        recent_predictions = FraudPrediction.objects.select_related(
            'job_posting'
        ).order_by('-created_at')[:10]
        
        for i, pred in enumerate(recent_predictions, 1):
            status_icon = {
                'legitimate': '✅',
                'fraudulent': '🚨',
                'suspicious': '⚠️'
            }.get(pred.prediction, '❓')
            
            confidence = pred.confidence_score
            job_title = pred.job_posting.title[:40]
            company = pred.job_posting.company_name[:20]
            
            print(f"{i:2d}. {status_icon} {job_title}...")
            print(f"     Company: {company}")
            print(f"     Prediction: {pred.prediction.upper()}")
            print(f"     Confidence: {confidence:.1%}")
            
            # Show fraud indicators if available
            if pred.fraud_indicators:
                indicators = pred.fraud_indicators[:2]  # Show first 2
                print(f"     Risk Factors: {', '.join(indicators)}")
            
            print()
        
        # High Risk Jobs
        high_confidence_fraud = FraudPrediction.objects.filter(
            prediction='fraudulent',
            confidence_score__gte=0.8
        ).select_related('job_posting')
        
        if high_confidence_fraud.exists():
            print("🚨 High-Confidence Fraudulent Jobs:")
            print("-" * 40)
            
            for pred in high_confidence_fraud[:5]:
                print(f"🚨 {pred.job_posting.title}")
                print(f"   Company: {pred.job_posting.company_name}")
                print(f"   Confidence: {pred.confidence_score:.1%}")
                if pred.fraud_indicators:
                    print(f"   Risk Factors: {', '.join(pred.fraud_indicators[:3])}")
                print()
        
        # Model Performance
        print("🤖 ML Model Performance:")
        print("-" * 30)
        
        models = MLModel.objects.filter(is_active=True)
        for model in models:
            print(f"📊 {model.name}")
            print(f"   Type: {model.get_model_type_display()}")
            print(f"   Accuracy: {model.accuracy:.1%}")
            print(f"   Predictions Made: {FraudPrediction.objects.filter(ml_model=model).count()}")
            print()
    
    else:
        print("⚠️  No predictions found. Run analysis:")
        print("   python manage.py analyze_real_job_fraud --save")
        print()
    
    # Action Items
    print("🎯 Next Steps:")
    print("-" * 15)
    
    unanalyzed = total_jobs - total_predictions
    if unanalyzed > 0:
        print(f"📝 {unanalyzed} jobs need analysis")
        print("   Run: python manage.py analyze_real_job_fraud --save")
    
    print("🖥️  View in admin: http://localhost:8000/admin/")
    print("📊 Access dashboard: http://localhost:8000/dashboard/")
    
    print()
    print("✅ Your JobGuard Pro is now using REAL data!")
    print("🛡️  Protecting job seekers with ML fraud detection!")

if __name__ == '__main__':
    show_realtime_summary()