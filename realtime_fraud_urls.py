"""
URL patterns for Real-Time Fraud Detection Dashboard
==================================================
"""

from django.urls import path
from django.contrib.admin.views.decorators import staff_member_required
from .realtime_dashboard_views import (
    RealTimeDashboardView,
    realtime_fraud_api,
    fraud_detection_summary,
    job_detail_with_prediction
)

app_name = 'realtime_fraud'

urlpatterns = [
    # Real-time dashboard
    path('realtime-dashboard/', 
         staff_member_required(RealTimeDashboardView.as_view()), 
         name='realtime_dashboard'),
    
    # API for real-time data
    path('api/realtime-fraud/', 
         realtime_fraud_api, 
         name='realtime_fraud_api'),
    
    # Admin fraud summary
    path('admin/fraud-summary/', 
         fraud_detection_summary, 
         name='fraud_summary'),
    
    # Job detail with prediction
    path('job/<int:job_id>/prediction/', 
         job_detail_with_prediction, 
         name='job_prediction'),
]