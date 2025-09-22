# dashboard/urls.py
from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.dashboard_redirect, name='dashboard_redirect'),
    path('job-seeker/', views.job_seeker_dashboard, name='job_seeker_dashboard'),
    path('job-seeker/search/', views.job_seeker_search, name='job_seeker_search'),
    path('job-seeker/safety/', views.job_seeker_safety_center, name='job_seeker_safety'),
    path('hr/', views.hr_dashboard, name='hr_dashboard'),
    path('admin/', views.admin_dashboard, name='admin_dashboard'),
    path('admin/realtime/', views.admin_dashboard, name='realtime_admin_dashboard'),
]