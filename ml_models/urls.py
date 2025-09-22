# ml_models/urls.py
"""
URL patterns for ML models app
"""
from django.urls import path
from . import views

app_name = 'ml_models'

urlpatterns = [
    # Dashboard
    path('', views.model_dashboard, name='dashboard'),
    path('ml-dashboard/', views.DashboardView.as_view(), name='ml_dashboard'),
    path('real-time-jobs/', views.real_time_jobs_view, name='real_time_jobs'),
    
    # Job Postings
    path('jobs/', views.job_posting_list, name='job_posting_list'),
    path('jobs/<int:job_id>/', views.job_posting_detail, name='job_posting_detail'),
    path('jobs/<int:job_id>/analyze/', views.analyze_job_posting, name='analyze_job_posting'),
    path('batch-analysis/', views.batch_analysis, name='batch_analysis'),
    
    # New ML Features
    path('predict-job/', views.PredictSingleJobView.as_view(), name='predict_job'),
    path('predict-job-public/', views.PublicJobPredictionView.as_view(), name='predict_job_public'),
    path('debug-jobs/', views.debug_jobs_view, name='debug_jobs'),
    path('upload-dataset/', views.DatasetUploadView.as_view(), name='upload_dataset'),
    path('model-stats/', views.ModelStatsView.as_view(), name='model_stats'),
    path('export-predictions/', views.export_predictions, name='export_predictions'),
    
    # Dataset Upload and Model Training
    path('dataset/upload/', views.dataset_upload_view, name='dataset_upload'),
    path('models/retrain/', views.retrain_models_view, name='retrain_models'),
    path('models/performance/', views.model_performance_view, name='model_performance'),
    
    # API Endpoints
    path('api/predict/', views.api_predict, name='api_predict'),
    path('api/job-prediction/', views.APIJobPredictionView.as_view(), name='api_job_prediction'),
    path('api/upload-dataset/', views.upload_dataset_api, name='upload_dataset_api'),
    

]