# authentication/models.py
from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    """
    Custom User model for JobGuard Pro with role-based access control
    """
    
    USER_ROLES = (
        ('job_seeker', 'Job Seeker'),
        ('hr_professional', 'HR Professional'),
        ('administrator', 'Administrator'),
    )
    
    email = models.EmailField(unique=True)
    role = models.CharField(max_length=20, choices=USER_ROLES, default='job_seeker')
    phone_number = models.CharField(max_length=15, blank=True, null=True)
    company_name = models.CharField(max_length=100, blank=True, null=True)
    location = models.CharField(max_length=100, blank=True, null=True)
    is_verified = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    USERNAME_FIELD = 'email'
    REQUIRED_FIELDS = ['username', 'first_name', 'last_name']
    
    def __str__(self):
        return f"{self.email} ({self.get_role_display()})"
    
    def is_job_seeker(self):
        return self.role == 'job_seeker'
    
    def is_hr_professional(self):
        return self.role == 'hr_professional'
    
    def is_administrator(self):
        return self.role == 'administrator'
    
    class Meta:
        db_table = 'auth_user'
        verbose_name = 'User'
        verbose_name_plural = 'Users'


class UserProfile(models.Model):
    """
    Extended user profile information
    """
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    bio = models.TextField(max_length=500, blank=True)
    # profile_picture = models.ImageField(upload_to='profile_pics/', blank=True, null=True)  # Temporarily disabled - requires Pillow
    skills = models.JSONField(default=list, blank=True)  # Store skills as JSON array
    experience_years = models.PositiveIntegerField(null=True, blank=True)
    linkedin_profile = models.URLField(blank=True, null=True)
    github_profile = models.URLField(blank=True, null=True)
    website = models.URLField(blank=True, null=True)
    
    # HR Professional specific fields
    company_size = models.CharField(max_length=50, blank=True, null=True)
    industry = models.CharField(max_length=100, blank=True, null=True)
    
    def __str__(self):
        return f"Profile of {self.user.email}"
    
    class Meta:
        db_table = 'user_profile'
        verbose_name = 'User Profile'
        verbose_name_plural = 'User Profiles'
