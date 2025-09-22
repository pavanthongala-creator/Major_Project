# authentication/admin_views.py
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib import messages
from django.core.paginator import Paginator
from django.db.models import Q
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.decorators import user_passes_test
from .models import User, UserProfile
from .forms import CustomUserRegistrationForm, UserUpdateForm
import json


def is_admin(user):
    """Check if user is administrator"""
    return user.is_authenticated and user.is_administrator()


@user_passes_test(is_admin)
def admin_user_management(request):
    """Admin interface for managing users"""
    
    # Search and filter
    search_query = request.GET.get('search', '')
    role_filter = request.GET.get('role', '')
    status_filter = request.GET.get('status', '')
    
    users = User.objects.all().select_related('userprofile')
    
    if search_query:
        users = users.filter(
            Q(first_name__icontains=search_query) |
            Q(last_name__icontains=search_query) |
            Q(email__icontains=search_query) |
            Q(username__icontains=search_query) |
            Q(company_name__icontains=search_query)
        )
    
    if role_filter:
        users = users.filter(role=role_filter)
    
    if status_filter == 'active':
        users = users.filter(is_active=True)
    elif status_filter == 'inactive':
        users = users.filter(is_active=False)
    elif status_filter == 'verified':
        users = users.filter(is_verified=True)
    elif status_filter == 'unverified':
        users = users.filter(is_verified=False)
    
    # Pagination
    paginator = Paginator(users, 20)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    # Statistics
    stats = {
        'total_users': User.objects.count(),
        'job_seekers': User.objects.filter(role='job_seeker').count(),
        'hr_professionals': User.objects.filter(role='hr_professional').count(),
        'administrators': User.objects.filter(role='administrator').count(),
        'active_users': User.objects.filter(is_active=True).count(),
        'verified_users': User.objects.filter(is_verified=True).count(),
    }
    
    context = {
        'page_obj': page_obj,
        'search_query': search_query,
        'role_filter': role_filter,
        'status_filter': status_filter,
        'stats': stats,
        'user_roles': User.USER_ROLES,
    }
    
    return render(request, 'authentication/admin_user_management.html', context)


@user_passes_test(is_admin)
def admin_create_user(request):
    """Create new user via admin interface"""
    if request.method == 'POST':
        form = CustomUserRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            messages.success(request, f'User {user.email} created successfully!')
            return redirect('authentication:admin_user_management')
        else:
            messages.error(request, 'Please correct the errors below.')
    else:
        form = CustomUserRegistrationForm()
    
    return render(request, 'authentication/admin_create_user.html', {'form': form})


@user_passes_test(is_admin)
def admin_edit_user(request, user_id):
    """Edit user via admin interface"""
    user = get_object_or_404(User, id=user_id)
    
    if request.method == 'POST':
        form = UserUpdateForm(request.POST, instance=user)
        if form.is_valid():
            form.save()
            messages.success(request, f'User {user.email} updated successfully!')
            return redirect('authentication:admin_user_management')
        else:
            messages.error(request, 'Please correct the errors below.')
    else:
        form = UserUpdateForm(instance=user)
    
    context = {
        'form': form,
        'user_obj': user,
    }
    
    return render(request, 'authentication/admin_edit_user.html', context)


@user_passes_test(is_admin)
@require_http_methods(["POST"])
def admin_toggle_user_status(request, user_id):
    """Toggle user active status"""
    user = get_object_or_404(User, id=user_id)
    user.is_active = not user.is_active
    user.save()
    
    status = "activated" if user.is_active else "deactivated"
    messages.success(request, f'User {user.email} has been {status}.')
    
    return redirect('authentication:admin_user_management')


@user_passes_test(is_admin)
@require_http_methods(["POST"])
def admin_verify_user(request, user_id):
    """Verify user account"""
    user = get_object_or_404(User, id=user_id)
    user.is_verified = True
    user.save()
    
    messages.success(request, f'User {user.email} has been verified.')
    return redirect('authentication:admin_user_management')


@user_passes_test(is_admin)
@require_http_methods(["POST"])
def admin_delete_user(request, user_id):
    """Delete user account"""
    user = get_object_or_404(User, id=user_id)
    
    # Prevent admin from deleting themselves
    if user == request.user:
        messages.error(request, 'You cannot delete your own account.')
        return redirect('authentication:admin_user_management')
    
    email = user.email
    user.delete()
    messages.success(request, f'User {email} has been deleted.')
    
    return redirect('authentication:admin_user_management')


@user_passes_test(is_admin)
def admin_user_stats(request):
    """Get user statistics for dashboard"""
    from django.db.models import Count
    from django.utils import timezone
    from datetime import timedelta
    
    # Basic stats
    total_users = User.objects.count()
    
    # Role distribution
    role_stats = User.objects.values('role').annotate(count=Count('id'))
    
    # Recent registrations (last 30 days)
    thirty_days_ago = timezone.now() - timedelta(days=30)
    recent_registrations = User.objects.filter(date_joined__gte=thirty_days_ago).count()
    
    # Active vs inactive
    active_users = User.objects.filter(is_active=True).count()
    inactive_users = User.objects.filter(is_active=False).count()
    
    # Verified vs unverified
    verified_users = User.objects.filter(is_verified=True).count()
    unverified_users = User.objects.filter(is_verified=False).count()
    
    # Latest users
    latest_users = User.objects.order_by('-date_joined')[:5]
    
    stats = {
        'total_users': total_users,
        'role_distribution': list(role_stats),
        'recent_registrations': recent_registrations,
        'active_users': active_users,
        'inactive_users': inactive_users,
        'verified_users': verified_users,
        'unverified_users': unverified_users,
        'latest_users': [
            {
                'name': f"{user.first_name} {user.last_name}",
                'email': user.email,
                'role': user.get_role_display(),
                'date_joined': user.date_joined.strftime('%Y-%m-%d %H:%M')
            }
            for user in latest_users
        ]
    }
    
    if request.headers.get('Accept') == 'application/json':
        return JsonResponse(stats)
    
    return render(request, 'authentication/admin_user_stats.html', {'stats': stats})