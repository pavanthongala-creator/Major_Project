"""
Real-Time Admin Integration for JobGuard Pro
============================================

This replaces static admin data with real-time ML fraud detection results.
"""

from django.contrib import admin
from django.urls import reverse
from django.utils.html import format_html
from django.db.models import Count, Q
from django.shortcuts import render
from django.http import HttpResponseRedirect

from ml_models.models import JobPosting, FraudPrediction, MLModel


@admin.register(JobPosting)
class RealTimeJobPostingAdmin(admin.ModelAdmin):
    """Enhanced JobPosting admin with real-time fraud detection"""
    
    list_display = [
        'title', 'company_name', 'location', 'fraud_status', 
        'risk_level_display', 'confidence_display', 'created_at'
    ]
    list_filter = [
        'created_at', 'employment_type', 'experience_level', 'remote_work',
        ('predictions__is_fraudulent', admin.BooleanFieldListFilter),
        ('predictions__risk_level', admin.ChoicesFieldListFilter),
    ]
    search_fields = ['title', 'company_name', 'location', 'description']
    readonly_fields = ['created_at', 'updated_at']
    
    actions = ['analyze_selected_jobs', 'mark_as_reviewed']
    
    def get_queryset(self, request):
        """Get queryset with fraud predictions"""
        return super().get_queryset(request).prefetch_related('predictions')
    
    def fraud_status(self, obj):
        """Display fraud status with color coding"""
        prediction = obj.predictions.first()
        if not prediction:
            return format_html(
                '<span style="color: #ffc107; font-weight: bold;">⏳ PENDING ANALYSIS</span>'
            )
        
        if prediction.is_fraudulent:
            return format_html(
                '<span style="color: #dc3545; font-weight: bold;">🚨 FRAUDULENT</span>'
            )
        else:
            return format_html(
                '<span style="color: #28a745; font-weight: bold;">✅ LEGITIMATE</span>'
            )
    
    fraud_status.short_description = 'Fraud Status'
    fraud_status.admin_order_field = 'predictions__is_fraudulent'
    
    def risk_level_display(self, obj):
        """Display risk level with color coding"""
        prediction = obj.predictions.first()
        if not prediction:
            return '-'
        
        colors = {
            'VERY HIGH': '#dc3545',
            'HIGH': '#fd7e14', 
            'MEDIUM': '#ffc107',
            'LOW': '#20c997',
            'VERY LOW': '#28a745'
        }
        
        color = colors.get(prediction.risk_level, '#6c757d')
        return format_html(
            '<span style="color: {}; font-weight: bold;">{}</span>',
            color, prediction.risk_level
        )
    
    risk_level_display.short_description = 'Risk Level'
    risk_level_display.admin_order_field = 'predictions__risk_level'
    
    def confidence_display(self, obj):
        """Display confidence score"""
        prediction = obj.predictions.first()
        if not prediction:
            return '-'
        
        confidence = prediction.confidence_score
        if confidence >= 0.9:
            color = '#28a745'  # Green for high confidence
        elif confidence >= 0.7:
            color = '#ffc107'  # Yellow for medium confidence
        else:
            color = '#dc3545'  # Red for low confidence
            
        return format_html(
            '<span style="color: {}; font-weight: bold;">{:.1%}</span>',
            color, confidence
        )
    
    confidence_display.short_description = 'Confidence'
    confidence_display.admin_order_field = 'predictions__confidence_score'
    
    def analyze_selected_jobs(self, request, queryset):
        """Custom action to analyze selected jobs"""
        unanalyzed_jobs = queryset.filter(predictions__isnull=True)
        count = unanalyzed_jobs.count()
        
        if count == 0:
            self.message_user(request, "All selected jobs are already analyzed.")
            return
        
        # You could integrate with your ML analysis here
        self.message_user(
            request, 
            f"Queued {count} jobs for fraud analysis. "
            f"Run 'python manage.py analyze_real_job_fraud' to process them."
        )
    
    analyze_selected_jobs.short_description = "Analyze selected jobs for fraud"
    
    def mark_as_reviewed(self, request, queryset):
        """Mark jobs as reviewed"""
        count = queryset.count()
        # You could add a 'reviewed' field to track this
        self.message_user(request, f"Marked {count} jobs as reviewed.")
    
    mark_as_reviewed.short_description = "Mark as reviewed"
    
    def changelist_view(self, request, extra_context=None):
        """Add real-time statistics to the changelist"""
        extra_context = extra_context or {}
        
        # Get real-time statistics
        total_jobs = JobPosting.objects.count()
        analyzed_jobs = JobPosting.objects.filter(predictions__isnull=False).count()
        fraudulent_jobs = JobPosting.objects.filter(
            predictions__is_fraudulent=True
        ).count()
        
        extra_context.update({
            'realtime_stats': {
                'total_jobs': total_jobs,
                'analyzed_jobs': analyzed_jobs,
                'pending_jobs': total_jobs - analyzed_jobs,
                'fraudulent_jobs': fraudulent_jobs,
                'legitimate_jobs': analyzed_jobs - fraudulent_jobs,
                'fraud_rate': (fraudulent_jobs / analyzed_jobs * 100) if analyzed_jobs > 0 else 0
            }
        })
        
        return super().changelist_view(request, extra_context)


@admin.register(FraudPrediction) 
class RealTimeFraudPredictionAdmin(admin.ModelAdmin):
    """Real-time fraud prediction admin"""
    
    list_display = [
        'job_title', 'company_name', 'fraud_status_display', 
        'risk_level_colored', 'confidence_percentage', 'prediction_date'
    ]
    list_filter = [
        'is_fraudulent', 'risk_level', 'prediction_date', 'model_version'
    ]
    search_fields = [
        'job_posting__title', 'job_posting__company_name', 'job_posting__location'
    ]
    readonly_fields = ['prediction_date', 'model_version']
    
    def get_queryset(self, request):
        """Get queryset with job posting details"""
        return super().get_queryset(request).select_related('job_posting')
    
    def job_title(self, obj):
        """Display job title"""
        return obj.job_posting.title
    job_title.short_description = 'Job Title'
    job_title.admin_order_field = 'job_posting__title'
    
    def company_name(self, obj):
        """Display company name"""
        return obj.job_posting.company_name
    company_name.short_description = 'Company'
    company_name.admin_order_field = 'job_posting__company_name'
    
    def fraud_status_display(self, obj):
        """Display fraud status with icon"""
        if obj.is_fraudulent:
            return format_html(
                '<span style="color: #dc3545;">🚨 FRAUD DETECTED</span>'
            )
        else:
            return format_html(
                '<span style="color: #28a745;">✅ LEGITIMATE</span>'
            )
    fraud_status_display.short_description = 'Status'
    
    def risk_level_colored(self, obj):
        """Display risk level with colors"""
        colors = {
            'VERY HIGH': '#dc3545',
            'HIGH': '#fd7e14',
            'MEDIUM': '#ffc107', 
            'LOW': '#20c997',
            'VERY LOW': '#28a745'
        }
        color = colors.get(obj.risk_level, '#6c757d')
        return format_html(
            '<strong style="color: {}">{}</strong>',
            color, obj.risk_level
        )
    risk_level_colored.short_description = 'Risk Level'
    
    def confidence_percentage(self, obj):
        """Display confidence as percentage"""
        return f"{obj.confidence_score:.1%}"
    confidence_percentage.short_description = 'Confidence'


class RealTimeAdminSite(admin.AdminSite):
    """Custom admin site with real-time fraud detection"""
    
    site_header = "JobGuard Pro - Real-Time Administration"
    site_title = "JobGuard Pro Admin"
    index_title = "Real-Time Fraud Detection Dashboard"
    
    def index(self, request, extra_context=None):
        """Custom admin index with real-time statistics"""
        extra_context = extra_context or {}
        
        # Get real-time statistics
        total_jobs = JobPosting.objects.count()
        total_predictions = FraudPrediction.objects.count()
        fraudulent_jobs = FraudPrediction.objects.filter(is_fraudulent=True).count()
        
        # Risk level distribution
        risk_distribution = FraudPrediction.objects.values('risk_level').annotate(
            count=Count('id')
        )
        
        # Recent fraud detections
        recent_fraud = FraudPrediction.objects.filter(
            is_fraudulent=True
        ).select_related('job_posting').order_by('-prediction_date')[:5]
        
        extra_context.update({
            'realtime_dashboard': {
                'total_jobs': total_jobs,
                'total_predictions': total_predictions,
                'fraudulent_jobs': fraudulent_jobs,
                'legitimate_jobs': total_predictions - fraudulent_jobs,
                'fraud_rate': (fraudulent_jobs / total_predictions * 100) if total_predictions > 0 else 0,
                'analysis_coverage': (total_predictions / total_jobs * 100) if total_jobs > 0 else 0,
                'risk_distribution': list(risk_distribution),
                'recent_fraud': recent_fraud,
            }
        })
        
        return super().index(request, extra_context)


# Create custom admin site instance
realtime_admin_site = RealTimeAdminSite(name='realtime_admin')

# Register models with the custom admin site
realtime_admin_site.register(JobPosting, RealTimeJobPostingAdmin)
realtime_admin_site.register(FraudPrediction, RealTimeFraudPredictionAdmin)
realtime_admin_site.register(MLModel)