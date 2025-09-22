# authentication/urls.py
from django.urls import path
from . import views, admin_views

app_name = 'authentication'

urlpatterns = [
    # Web views
    path('', views.home_view, name='home'),
    path('register/', views.RegisterView.as_view(), name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('profile/', views.profile_view, name='profile'),
    path('profile/edit/', views.edit_profile_view, name='edit_profile'),
    
    # Admin user management
    path('admin/users/', admin_views.admin_user_management, name='admin_user_management'),
    path('admin/users/create/', admin_views.admin_create_user, name='admin_create_user'),
    path('admin/users/<int:user_id>/edit/', admin_views.admin_edit_user, name='admin_edit_user'),
    path('admin/users/<int:user_id>/toggle-status/', admin_views.admin_toggle_user_status, name='admin_toggle_user_status'),
    path('admin/users/<int:user_id>/verify/', admin_views.admin_verify_user, name='admin_verify_user'),
    path('admin/users/<int:user_id>/delete/', admin_views.admin_delete_user, name='admin_delete_user'),
    path('admin/users/stats/', admin_views.admin_user_stats, name='admin_user_stats'),
    
    # API endpoints
    path('api/register/', views.api_register, name='api_register'),
    path('api/login/', views.api_login, name='api_login'),
    path('api/logout/', views.api_logout, name='api_logout'),
    path('api/profile/', views.api_profile, name='api_profile'),
]