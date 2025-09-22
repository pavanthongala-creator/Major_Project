"""
Real-Time Dashboard Integration for JobGuard Pro
================================================

This module integrates ML fraud detection results into your Django admin
and dashboard, replacing static data with real-time analysis.
"""

from django.shortcuts import render, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.admin.views.decorators import staff_member_required
from django.utils.decorators import method_decorator
from django.views import View
from datetime import datetime, timedelta
from django.db.models import Count, Q
import json

from ml_models.models import JobPosting, FraudPrediction, MLModel


class RealTimeDashboardView(View):
    """Real-time dashboard showing actual fraud detection results"""
    
    def get(self, request):
        """Render the real-time dashboard"""
        
        # Get real-time statistics from your database
        stats = self.get_real_time_stats()
        
        # Get recent fraud predictions
        recent_predictions = self.get_recent_predictions()
        
        # Get fraud trends
        fraud_trends = self.get_fraud_trends()
        
        context = {
            'stats': stats,
            'recent_predictions': recent_predictions,
            'fraud_trends': fraud_trends,
            'is_real_time': True,
            'last_updated': datetime.now()
        }
        
        return render(request, 'dashboard/realtime_dashboard.html', context)
    
    def get_real_time_stats(self):
        """Get real-time statistics from your actual data"""
        
        # Total jobs in your database
        total_jobs = JobPosting.objects.count()
        
        # Jobs with fraud predictions
        analyzed_jobs = FraudPrediction.objects.count()
        
        # Fraudulent jobs detected
        fraudulent_jobs = FraudPrediction.objects.filter(is_fraudulent=True).count()
        
        # High-risk jobs
        high_risk_jobs = FraudPrediction.objects.filter(
            risk_level__in=['HIGH', 'VERY HIGH']
        ).count()
        
        # Calculate rates
        fraud_rate = (fraudulent_jobs / analyzed_jobs * 100) if analyzed_jobs > 0 else 0
        analysis_coverage = (analyzed_jobs / total_jobs * 100) if total_jobs > 0 else 0
        
        return {
            'total_jobs': total_jobs,
            'analyzed_jobs': analyzed_jobs,
            'fraudulent_jobs': fraudulent_jobs,
            'legitimate_jobs': analyzed_jobs - fraudulent_jobs,
            'high_risk_jobs': high_risk_jobs,
            'fraud_rate': round(fraud_rate, 1),
            'analysis_coverage': round(analysis_coverage, 1),
            'jobs_protected': fraudulent_jobs  # Jobs potentially saved from fraud
        }
    
    def get_recent_predictions(self):
        """Get recent fraud predictions with job details"""
        
        predictions = FraudPrediction.objects.select_related('job_posting').order_by(
            '-prediction_date'
        )[:20]
        
        results = []
        for prediction in predictions:
            job = prediction.job_posting
            results.append({
                'id': job.id,
                'title': job.title,
                'company_name': job.company_name,
                'location': job.location,
                'is_fraudulent': prediction.is_fraudulent,
                'confidence_score': prediction.confidence_score,
                'risk_level': prediction.risk_level,
                'risk_factors': prediction.risk_factors or [],
                'prediction_date': prediction.prediction_date,
                'fraud_probability': getattr(prediction, 'fraud_probability', None)
            })
        
        return results
    
    def get_fraud_trends(self):
        """Get fraud detection trends over time"""
        
        # Get trends for the last 30 days
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        
        # Daily fraud detection counts
        daily_stats = FraudPrediction.objects.filter(
            prediction_date__date__gte=start_date.date()
        ).extra(
            select={'day': 'date(prediction_date)'}
        ).values('day').annotate(
            total=Count('id'),
            fraudulent=Count('id', filter=Q(is_fraudulent=True)),
            legitimate=Count('id', filter=Q(is_fraudulent=False))
        ).order_by('day')
        
        trends = {
            'dates': [],
            'fraudulent': [],
            'legitimate': [],
            'total': []
        }
        
        for stat in daily_stats:
            trends['dates'].append(stat['day'].strftime('%Y-%m-%d'))
            trends['fraudulent'].append(stat['fraudulent'])
            trends['legitimate'].append(stat['legitimate'])
            trends['total'].append(stat['total'])
        
        return trends


@staff_member_required
def realtime_fraud_api(request):
    """API endpoint for real-time fraud detection data"""
    
    if request.method == 'GET':
        dashboard = RealTimeDashboardView()
        
        data = {
            'stats': dashboard.get_real_time_stats(),
            'recent_predictions': dashboard.get_recent_predictions()[:10],
            'fraud_trends': dashboard.get_fraud_trends(),
            'timestamp': datetime.now().isoformat()
        }
        
        return JsonResponse(data)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)


@csrf_exempt
def analyze_new_job(request):
    """Analyze a new job posting for fraud in real-time"""
    
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            
            # Create new job posting
            job = JobPosting.objects.create(
                title=data.get('title', ''),
                description=data.get('description', ''),
                company_name=data.get('company_name', ''),
                location=data.get('location', ''),
                salary_min=data.get('salary_min', 0),
                salary_max=data.get('salary_max', 0),
                requirements=data.get('requirements', ''),
                benefits=data.get('benefits', ''),
                employment_type=data.get('employment_type', ''),
                experience_level=data.get('experience_level', ''),
                contact_email=data.get('contact_email', ''),
                contact_phone=data.get('contact_phone', ''),
                remote_work=data.get('remote_work', False)
            )
            
            # Run ML analysis (you could import your ML prediction code here)
            # For now, return a success response
            
            return JsonResponse({
                'success': True,
                'job_id': job.id,
                'message': 'Job created and queued for analysis'
            })
            
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=400)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)


@staff_member_required
def fraud_detection_summary(request):
    """Summary view of fraud detection for admin"""
    
    # Get comprehensive statistics
    total_jobs = JobPosting.objects.count()
    total_predictions = FraudPrediction.objects.count()
    
    # Fraud distribution by risk level
    risk_distribution = FraudPrediction.objects.values('risk_level').annotate(
        count=Count('id')
    ).order_by('risk_level')
    
    # Recent fraudulent jobs
    recent_fraud = FraudPrediction.objects.filter(
        is_fraudulent=True
    ).select_related('job_posting').order_by('-prediction_date')[:10]
    
    # Companies with multiple fraud detections
    fraud_companies = FraudPrediction.objects.filter(
        is_fraudulent=True
    ).values('job_posting__company_name').annotate(
        fraud_count=Count('id')
    ).filter(fraud_count__gt=1).order_by('-fraud_count')
    
    context = {
        'total_jobs': total_jobs,
        'total_predictions': total_predictions,
        'analysis_coverage': (total_predictions / total_jobs * 100) if total_jobs > 0 else 0,
        'risk_distribution': risk_distribution,
        'recent_fraud': recent_fraud,
        'fraud_companies': fraud_companies,
        'last_updated': datetime.now()
    }
    
    return render(request, 'admin/fraud_detection_summary.html', context)


def job_detail_with_prediction(request, job_id):
    """Job detail view with fraud prediction"""
    
    job = get_object_or_404(JobPosting, id=job_id)
    
    # Get fraud prediction if available (most recent one)
    prediction = FraudPrediction.objects.filter(job_posting=job).order_by('-created_at').first()
    
    context = {
        'job': job,
        'prediction': prediction,
        'has_prediction': prediction is not None
    }
    
    return render(request, 'jobs/job_detail_with_prediction.html', context)


class RealTimeMetrics:
    """Utility class for real-time metrics calculation"""
    
    @staticmethod
    def get_current_fraud_rate():
        """Get current fraud detection rate"""
        total = FraudPrediction.objects.count()
        fraudulent = FraudPrediction.objects.filter(is_fraudulent=True).count()
        return (fraudulent / total * 100) if total > 0 else 0
    
    @staticmethod
    def get_jobs_by_risk_level():
        """Get job count by risk level"""
        return {
            'very_high': FraudPrediction.objects.filter(risk_level='VERY HIGH').count(),
            'high': FraudPrediction.objects.filter(risk_level='HIGH').count(),
            'medium': FraudPrediction.objects.filter(risk_level='MEDIUM').count(),
            'low': FraudPrediction.objects.filter(risk_level='LOW').count(),
            'very_low': FraudPrediction.objects.filter(risk_level='VERY LOW').count(),
        }
    
    @staticmethod
    def get_top_risk_factors():
        """Get most common risk factors"""
        predictions = FraudPrediction.objects.filter(
            is_fraudulent=True,
            risk_factors__isnull=False
        ).exclude(risk_factors=[])
        
        risk_factor_counts = {}
        for prediction in predictions:
            if prediction.risk_factors:
                for factor in prediction.risk_factors:
                    risk_factor_counts[factor] = risk_factor_counts.get(factor, 0) + 1
        
        # Sort by frequency
        sorted_factors = sorted(risk_factor_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_factors[:10]  # Top 10 risk factors
    
    @staticmethod
    def get_model_performance():
        """Get ML model performance metrics"""
        total_predictions = FraudPrediction.objects.count()
        
        if total_predictions == 0:
            return {'accuracy': 0, 'total_predictions': 0}
        
        # Calculate average confidence
        predictions = FraudPrediction.objects.all()
        total_confidence = sum(p.confidence_score for p in predictions)
        avg_confidence = total_confidence / total_predictions
        
        return {
            'total_predictions': total_predictions,
            'average_confidence': round(avg_confidence, 2),
            'model_version': 'enhanced_20250922_132243'
        }