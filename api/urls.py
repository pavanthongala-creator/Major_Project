# api/urls.py
from django.urls import path
from . import views

app_name = 'api'

urlpatterns = [
    path('analyze/single/', views.analyze_single_job, name='analyze_single'),
    path('analyze/batch/', views.analyze_batch_jobs, name='analyze_batch'),
    path('results/<int:result_id>/', views.get_analysis_result, name='get_result'),
]