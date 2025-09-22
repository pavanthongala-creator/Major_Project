# reports/urls.py
from django.urls import path
from . import views

app_name = 'reports'

urlpatterns = [
    path('', views.reports_list, name='reports_list'),
    path('<int:report_id>/', views.report_detail, name='report_detail'),
    path('<int:report_id>/pdf/', views.report_pdf, name='report_pdf'),
]