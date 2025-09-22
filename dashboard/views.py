# dashboard/views.py
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.contrib import messages
from django.db.models import Count, Q
from django.core.paginator import Paginator
from django.utils import timezone
from datetime import timedelta
from ml_models.models import JobPosting, FraudPrediction, MLModel
from authentication.models import User

@login_required
def dashboard_redirect(request):
    """Redirect user to appropriate dashboard based on role"""
    user_role = getattr(request.user, 'role', 'job_seeker')
    
    if user_role == 'administrator':
        return redirect('dashboard:admin_dashboard')
    elif user_role == 'hr_professional':
        return redirect('dashboard:hr_dashboard')
    else:
        return redirect('dashboard:job_seeker_dashboard')

@login_required
def job_seeker_dashboard(request):
    """Enhanced dashboard for job seekers with real-time data"""
    from django.db.models import Count, Q
    from datetime import datetime, timedelta
    from django.utils import timezone
    
    user = request.user
    
    # Real-time job statistics
    total_jobs = JobPosting.objects.count()
    legitimate_jobs = FraudPrediction.objects.filter(prediction='legitimate').count()
    fraudulent_jobs = FraudPrediction.objects.filter(prediction='fraudulent').count()
    suspicious_jobs = FraudPrediction.objects.filter(prediction='suspicious').count()
    unanalyzed_jobs = total_jobs - FraudPrediction.objects.count()
    
    # Recent job postings (last 7 days)
    last_week = timezone.now() - timedelta(days=7)
    recent_jobs = JobPosting.objects.filter(
        posted_date__gte=last_week
    ).prefetch_related('predictions').order_by('-posted_date')[:6]
    
    # Top safe companies (companies with most legitimate jobs)
    safe_companies = FraudPrediction.objects.filter(
        prediction='legitimate'
    ).values('job_posting__company_name').annotate(
        safe_job_count=Count('id')
    ).filter(safe_job_count__gte=2).order_by('-safe_job_count')[:5]
    
    # Recent fraud alerts
    recent_fraud_alerts = FraudPrediction.objects.filter(
        prediction='fraudulent',
        created_at__gte=last_week
    ).select_related('job_posting').order_by('-created_at')[:3]
    
    # Job categories with fraud statistics
    job_categories = JobPosting.objects.values('employment_type').annotate(
        job_count=Count('id'),
        fraud_count=Count('predictions', filter=Q(predictions__prediction='fraudulent')),
        safe_count=Count('predictions', filter=Q(predictions__prediction='legitimate'))
    ).exclude(employment_type__isnull=True).exclude(employment_type='')
    
    # User activity statistics (if we had user job interactions)
    # For now, we'll use placeholder data
    user_stats = {
        'jobs_viewed': 0,  # We can implement this later with user activity tracking
        'jobs_saved': 0,   # Placeholder for saved jobs feature
        'fraud_reports': 0, # Placeholder for user fraud reporting
    }
    
    # Protection effectiveness
    total_analyzed = FraudPrediction.objects.count()
    fraud_detection_rate = round((fraudulent_jobs / max(total_jobs, 1)) * 100, 1) if total_jobs > 0 else 0
    protection_rate = round(((legitimate_jobs + suspicious_jobs) / max(total_analyzed, 1)) * 100, 1) if total_analyzed > 0 else 0
    
    context = {
        'user_role': 'Job Seeker',
        'dashboard_title': 'Job Seeker Dashboard',
        'user': user,
        
        # Main statistics
        'total_jobs': total_jobs,
        'legitimate_jobs': legitimate_jobs,
        'fraudulent_jobs': fraudulent_jobs,
        'suspicious_jobs': suspicious_jobs,
        'unanalyzed_jobs': unanalyzed_jobs,
        'fraud_detection_rate': fraud_detection_rate,
        'protection_rate': protection_rate,
        
        # Recent data
        'recent_jobs': recent_jobs,
        'safe_companies': safe_companies,
        'recent_fraud_alerts': recent_fraud_alerts,
        'job_categories': job_categories,
        
        # User-specific data
        'user_stats': user_stats,
        
        # Time context
        'last_updated': timezone.now(),
    }
    return render(request, 'dashboard/job_seeker.html', context)


@login_required
def job_seeker_search(request):
    """Enhanced job search interface for job seekers"""
    from django.core.paginator import Paginator
    from django.db.models import Q
    
    # Search parameters
    search_query = request.GET.get('search', '')
    location_filter = request.GET.get('location', '')
    employment_type = request.GET.get('employment_type', '')
    safety_level = request.GET.get('safety', '')  # fraud, suspicious, safe, unverified
    salary_min = request.GET.get('salary_min', '')
    
    # Base queryset with fraud predictions
    jobs = JobPosting.objects.select_related().prefetch_related('predictions')
    
    # Apply filters
    if search_query:
        jobs = jobs.filter(
            Q(title__icontains=search_query) |
            Q(company_name__icontains=search_query) |
            Q(description__icontains=search_query)
        )
    
    if location_filter:
        jobs = jobs.filter(location__icontains=location_filter)
        
    if employment_type:
        jobs = jobs.filter(employment_type=employment_type)
        
    if salary_min:
        try:
            jobs = jobs.filter(salary_min__gte=int(salary_min))
        except ValueError:
            pass
    
    # Safety level filtering
    if safety_level == 'safe':
        jobs = jobs.filter(predictions__prediction='legitimate')
    elif safety_level == 'suspicious':
        jobs = jobs.filter(predictions__prediction='suspicious')
    elif safety_level == 'fraud':
        jobs = jobs.filter(predictions__prediction='fraudulent')
    elif safety_level == 'unverified':
        jobs = jobs.filter(predictions__isnull=True)
    elif safety_level == 'verified_only':
        jobs = jobs.exclude(predictions__isnull=True)
    
    # Default to safe jobs if no filter specified
    if not safety_level:
        jobs = jobs.exclude(predictions__prediction='fraudulent')
    
    # Pagination
    paginator = Paginator(jobs.distinct(), 12)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    # Search statistics
    stats = {
        'total_results': jobs.distinct().count(),
        'safe_jobs': jobs.filter(predictions__prediction='legitimate').distinct().count(),
        'suspicious_jobs': jobs.filter(predictions__prediction='suspicious').distinct().count(),
        'unverified_jobs': jobs.filter(predictions__isnull=True).distinct().count(),
    }
    
    context = {
        'page_obj': page_obj,
        'search_query': search_query,
        'location_filter': location_filter,
        'employment_type': employment_type,
        'safety_level': safety_level,
        'salary_min': salary_min,
        'stats': stats,
        'employment_types': JobPosting.objects.values_list('employment_type', flat=True).distinct().exclude(employment_type__isnull=True),
    }
    
    return render(request, 'dashboard/job_seeker_search.html', context)


@login_required
def job_seeker_safety_center(request):
    """Safety center with fraud prevention resources"""
    from datetime import timedelta
    from django.utils import timezone
    
    # Recent fraud statistics
    last_30_days = timezone.now() - timedelta(days=30)
    recent_fraud_stats = {
        'new_fraud_detected': FraudPrediction.objects.filter(
            prediction='fraudulent',
            created_at__gte=last_30_days
        ).count(),
        'users_protected': JobPosting.objects.filter(
            predictions__prediction='fraudulent',
            predictions__created_at__gte=last_30_days
        ).count(),
        'most_dangerous_companies': FraudPrediction.objects.filter(
            prediction='fraudulent'
        ).values('job_posting__company_name').annotate(
            fraud_count=Count('id')
        ).filter(fraud_count__gte=2).order_by('-fraud_count')[:5],
    }
    
    # Safety tips with priority levels
    safety_tips = [
        {
            'priority': 'critical',
            'icon': 'fa-exclamation-triangle',
            'title': 'Never Pay Upfront',
            'description': 'Legitimate employers never ask for money, training fees, or equipment purchases.',
            'color': 'danger'
        },
        {
            'priority': 'high',
            'icon': 'fa-shield-alt',
            'title': 'Verify Company Information',
            'description': 'Always research the company independently and verify their contact information.',
            'color': 'warning'
        },
        {
            'priority': 'medium',
            'icon': 'fa-search',
            'title': 'Use JobGuard Detection',
            'description': 'Always check fraud detection results before applying to any job posting.',
            'color': 'info'
        },
        {
            'priority': 'medium',
            'icon': 'fa-users',
            'title': 'Trust Your Network',
            'description': 'Ask friends, family, or career advisors if something seems suspicious.',
            'color': 'success'
        }
    ]
    
    context = {
        'recent_fraud_stats': recent_fraud_stats,
        'safety_tips': safety_tips,
    }
    
    return render(request, 'dashboard/job_seeker_safety.html', context)


@login_required
def hr_dashboard(request):
    """Dashboard for HR professionals"""
    # Get HR-specific statistics
    total_jobs = JobPosting.objects.count()
    active_models = MLModel.objects.filter(is_active=True).count()
    recent_predictions = FraudPrediction.objects.select_related('job_posting').order_by('-created_at')[:5]
    
    context = {
        'user_role': 'HR Professional',
        'dashboard_title': 'HR Professional Dashboard',
        'total_jobs': total_jobs,
        'active_models': active_models,
        'recent_predictions': recent_predictions,
        'applications_received': 342,  # This would come from actual data
        'quality_score': 92,  # This would be calculated
        'positions_to_fill': 8,  # This would come from actual data
    }
    return render(request, 'dashboard/hr_professional.html', context)

@login_required
def admin_dashboard(request):
    """Dashboard for administrators with real-time fraud detection data"""
    # Get real user statistics
    total_users = User.objects.count()
    job_seekers = User.objects.filter(role='job_seeker').count()
    hr_professionals = User.objects.filter(role='hr_professional').count()
    administrators = User.objects.filter(role='administrator').count()
    
    # Get real job and prediction statistics
    total_jobs = JobPosting.objects.count()
    total_predictions = FraudPrediction.objects.count()
    fraudulent_jobs = FraudPrediction.objects.filter(prediction='fraudulent').count()
    legitimate_jobs = FraudPrediction.objects.filter(prediction='legitimate').count()
    suspicious_jobs = FraudPrediction.objects.filter(prediction='suspicious').count()
    
    # Calculate real fraud detection rate
    fraud_rate = (fraudulent_jobs / total_predictions * 100) if total_predictions > 0 else 0
    analysis_coverage = (total_predictions / total_jobs * 100) if total_jobs > 0 else 0
    
    # Get active models with real data
    active_models = MLModel.objects.filter(is_active=True).count()
    
    # Real model performance from database
    model_performance = []
    for model in MLModel.objects.filter(is_active=True):
        predictions_count = FraudPrediction.objects.filter(ml_model=model).count()
        model_performance.append({
            'name': model.name,
            'accuracy': model.accuracy or 0,
            'predictions_made': predictions_count,
            'status': 'success' if (model.accuracy or 0) > 0.8 else 'warning'
        })
    
    # Recent real fraud predictions
    recent_fraud_predictions = FraudPrediction.objects.filter(
        prediction='fraudulent'
    ).select_related('job_posting').order_by('-created_at')[:5]
    
    # High-risk jobs needing review
    high_risk_jobs = FraudPrediction.objects.filter(
        prediction__in=['fraudulent', 'suspicious'],
        confidence_score__gte=0.7
    ).select_related('job_posting').count()
    
    # Job protection statistics
    jobs_protected = fraudulent_jobs  # Jobs flagged as fraudulent = job seekers protected
    
    context = {
        'user_role': 'Administrator',
        'dashboard_title': 'Administrator Dashboard - Real-Time Data',
        
        # Real user statistics
        'total_users': total_users,
        'job_seekers': job_seekers,
        'hr_professionals': hr_professionals,
        'administrators': administrators,
        
        # Real job and fraud statistics
        'total_jobs': total_jobs,
        'total_predictions': total_predictions,
        'fraudulent_jobs': fraudulent_jobs,
        'legitimate_jobs': legitimate_jobs,
        'suspicious_jobs': suspicious_jobs,
        'fraud_rate': round(fraud_rate, 1),
        'analysis_coverage': round(analysis_coverage, 1),
        'jobs_protected': jobs_protected,
        'high_risk_jobs': high_risk_jobs,
        
        # Real ML model data
        'active_models': active_models,
        'model_performance': model_performance,
        'recent_fraud_predictions': recent_fraud_predictions,
        
        # System status (can be enhanced with real monitoring later)
        'system_uptime': 99.9,
        'is_realtime_data': True,  # Flag to indicate we're using real data
    }
    return render(request, 'dashboard/admin.html', context)
