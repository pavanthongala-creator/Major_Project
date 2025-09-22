# dashboard/models.py
from django.db import models
from django.contrib.auth import get_user_model
from django.utils import timezone
from datetime import timedelta

User = get_user_model()


class DashboardMetrics(models.Model):
    """
    Model to store dashboard metrics and statistics
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    
    # Job analysis metrics
    total_jobs_analyzed = models.PositiveIntegerField(default=0)
    jobs_analyzed_today = models.PositiveIntegerField(default=0)
    jobs_analyzed_this_week = models.PositiveIntegerField(default=0)
    jobs_analyzed_this_month = models.PositiveIntegerField(default=0)
    
    # Fraud detection metrics
    total_fraudulent_detected = models.PositiveIntegerField(default=0)
    fraudulent_detected_today = models.PositiveIntegerField(default=0)
    fraudulent_detected_this_week = models.PositiveIntegerField(default=0)
    fraudulent_detected_this_month = models.PositiveIntegerField(default=0)
    
    # User engagement metrics
    last_login = models.DateTimeField(null=True, blank=True)
    total_sessions = models.PositiveIntegerField(default=0)
    total_time_spent = models.DurationField(default=timedelta())  # Total time on platform
    
    # System performance metrics (for admin users)
    avg_processing_time = models.FloatField(default=0.0)  # Average ML processing time
    system_uptime = models.FloatField(default=100.0)  # System uptime percentage
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'dashboard_metrics'
        verbose_name = 'Dashboard Metrics'
        verbose_name_plural = 'Dashboard Metrics'
    
    def __str__(self):
        return f"Metrics for {self.user.email}"
    
    @property
    def fraud_detection_rate(self):
        if self.total_jobs_analyzed > 0:
            return (self.total_fraudulent_detected / self.total_jobs_analyzed) * 100
        return 0
    
    @property
    def jobs_saved_from_fraud(self):
        """Estimate of job seekers potentially saved from fraud"""
        return self.total_fraudulent_detected


class UserActivity(models.Model):
    """
    Model to track user activities for dashboard analytics
    """
    ACTIVITY_TYPES = (
        ('login', 'Login'),
        ('logout', 'Logout'),
        ('job_analysis', 'Job Analysis'),
        ('report_generation', 'Report Generation'),
        ('batch_analysis', 'Batch Analysis'),
        ('profile_update', 'Profile Update'),
        ('settings_change', 'Settings Change'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    activity_type = models.CharField(max_length=30, choices=ACTIVITY_TYPES)
    description = models.CharField(max_length=255)
    metadata = models.JSONField(default=dict, blank=True)
    
    # Context information
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.TextField(blank=True)
    session_id = models.CharField(max_length=40, blank=True)
    
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'user_activities'
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['user', 'timestamp']),
            models.Index(fields=['activity_type']),
        ]
    
    def __str__(self):
        return f"{self.user.email} - {self.get_activity_type_display()}"


class Notification(models.Model):
    """
    Model to store user notifications
    """
    NOTIFICATION_TYPES = (
        ('info', 'Information'),
        ('warning', 'Warning'),
        ('error', 'Error'),
        ('success', 'Success'),
        ('fraud_alert', 'Fraud Alert'),
        ('system_update', 'System Update'),
    )
    
    PRIORITY_LEVELS = (
        ('low', 'Low'),
        ('medium', 'Medium'),
        ('high', 'High'),
        ('urgent', 'Urgent'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    notification_type = models.CharField(max_length=20, choices=NOTIFICATION_TYPES)
    priority = models.CharField(max_length=10, choices=PRIORITY_LEVELS, default='medium')
    
    title = models.CharField(max_length=200)
    message = models.TextField()
    action_url = models.URLField(blank=True, null=True)
    action_text = models.CharField(max_length=50, blank=True)
    
    # Status
    is_read = models.BooleanField(default=False)
    is_dismissed = models.BooleanField(default=False)
    
    # Timing
    created_at = models.DateTimeField(auto_now_add=True)
    read_at = models.DateTimeField(null=True, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        db_table = 'notifications'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', 'is_read']),
            models.Index(fields=['priority']),
        ]
    
    def __str__(self):
        return f"{self.title} - {self.user.email}"
    
    def mark_as_read(self):
        if not self.is_read:
            self.is_read = True
            self.read_at = timezone.now()
            self.save(update_fields=['is_read', 'read_at'])
    
    @property
    def is_expired(self):
        if self.expires_at:
            return timezone.now() > self.expires_at
        return False


class DashboardWidget(models.Model):
    """
    Model to store user dashboard widget preferences
    """
    WIDGET_TYPES = (
        ('job_analysis_stats', 'Job Analysis Statistics'),
        ('fraud_detection_chart', 'Fraud Detection Chart'),
        ('recent_activities', 'Recent Activities'),
        ('top_companies', 'Top Companies Analyzed'),
        ('ml_model_performance', 'ML Model Performance'),
        ('fraud_trends', 'Fraud Trends'),
        ('system_health', 'System Health'),
        ('user_leaderboard', 'User Leaderboard'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    widget_type = models.CharField(max_length=30, choices=WIDGET_TYPES)
    
    # Position and size
    position_x = models.PositiveIntegerField(default=0)
    position_y = models.PositiveIntegerField(default=0)
    width = models.PositiveIntegerField(default=4)  # Grid units
    height = models.PositiveIntegerField(default=3)  # Grid units
    
    # Configuration
    is_visible = models.BooleanField(default=True)
    is_minimized = models.BooleanField(default=False)
    configuration = models.JSONField(default=dict, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'dashboard_widgets'
        unique_together = ['user', 'widget_type']
    
    def __str__(self):
        return f"{self.user.email} - {self.get_widget_type_display()}"


class AlertRule(models.Model):
    """
    Model to store user-defined alert rules
    """
    CONDITION_TYPES = (
        ('fraud_rate_threshold', 'Fraud Rate Threshold'),
        ('high_confidence_fraud', 'High Confidence Fraud Detection'),
        ('suspicious_company', 'Suspicious Company Pattern'),
        ('unusual_salary', 'Unusual Salary Range'),
        ('bulk_fraud_detection', 'Bulk Fraud Detection'),
    )
    
    ACTION_TYPES = (
        ('email_notification', 'Email Notification'),
        ('dashboard_alert', 'Dashboard Alert'),
        ('sms_notification', 'SMS Notification'),
        ('webhook', 'Webhook'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length=100)
    description = models.TextField(blank=True)
    
    # Rule conditions
    condition_type = models.CharField(max_length=30, choices=CONDITION_TYPES)
    condition_parameters = models.JSONField(default=dict)
    
    # Rule actions
    action_type = models.CharField(max_length=30, choices=ACTION_TYPES)
    action_parameters = models.JSONField(default=dict)
    
    # Status
    is_active = models.BooleanField(default=True)
    
    # Statistics
    trigger_count = models.PositiveIntegerField(default=0)
    last_triggered = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'alert_rules'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.user.email}"
