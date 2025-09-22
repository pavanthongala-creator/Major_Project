# authentication/admin.py
from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.utils.translation import gettext_lazy as _
from .models import User, UserProfile


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    """
    Custom User Admin interface
    """
    fieldsets = (
        (None, {'fields': ('username', 'password')}),
        (_('Personal info'), {
            'fields': ('first_name', 'last_name', 'email', 'phone_number', 'location')
        }),
        (_('JobGuard Pro info'), {
            'fields': ('role', 'company_name', 'is_verified')
        }),
        (_('Permissions'), {
            'fields': ('is_active', 'is_staff', 'is_superuser', 'groups', 'user_permissions'),
        }),
        (_('Important dates'), {'fields': ('last_login', 'date_joined')}),
    )
    
    add_fieldsets = (
        (None, {
            'classes': ('wide',),
            'fields': ('username', 'email', 'first_name', 'last_name', 'role', 
                      'password1', 'password2'),
        }),
    )
    
    list_display = ('username', 'email', 'first_name', 'last_name', 'role', 
                   'is_verified', 'is_active', 'created_at')
    list_filter = ('role', 'is_verified', 'is_active', 'is_staff', 'created_at')
    search_fields = ('username', 'email', 'first_name', 'last_name', 'company_name')
    ordering = ('-created_at',)
    date_hierarchy = 'created_at'
    
    def get_queryset(self, request):
        return super().get_queryset(request).select_related('userprofile')


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    """
    User Profile Admin interface
    """
    list_display = ('user', 'get_user_email', 'get_user_role', 'experience_years', 
                   'company_size', 'industry')
    list_filter = ('user__role', 'experience_years', 'company_size', 'industry')
    search_fields = ('user__email', 'user__first_name', 'user__last_name', 
                    'bio', 'industry')
    readonly_fields = ('user',)
    
    fieldsets = (
        (_('User Information'), {
            'fields': ('user',)
        }),
        (_('Profile Details'), {
            'fields': ('bio', 'profile_picture', 'skills', 'experience_years')
        }),
        (_('Social Links'), {
            'fields': ('linkedin_profile', 'github_profile', 'website')
        }),
        (_('Professional Info'), {
            'fields': ('company_size', 'industry')
        }),
    )
    
    def get_user_email(self, obj):
        return obj.user.email
    get_user_email.short_description = 'Email'
    get_user_email.admin_order_field = 'user__email'
    
    def get_user_role(self, obj):
        return obj.user.get_role_display()
    get_user_role.short_description = 'Role'
    get_user_role.admin_order_field = 'user__role'
