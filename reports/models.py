# reports/models.py
from django.db import models
from django.contrib.auth import get_user_model
from django.core.validators import MinValueValidator, MaxValueValidator

User = get_user_model()


class ReportTemplate(models.Model):
    """
    Model to store report templates for different types of analysis
    """
    TEMPLATE_TYPES = (
        ('fraud_summary', 'Fraud Summary Report'),
        ('company_analysis', 'Company Analysis Report'),
        ('trend_analysis', 'Trend Analysis Report'),
        ('user_activity', 'User Activity Report'),
        ('system_performance', 'System Performance Report'),
    )
    
    name = models.CharField(max_length=100)
    template_type = models.CharField(max_length=30, choices=TEMPLATE_TYPES)
    description = models.TextField(blank=True)
    
    # Template configuration
    template_config = models.JSONField(default=dict)
    chart_configs = models.JSONField(default=list)
    
    # Permissions
    is_public = models.BooleanField(default=False)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE)
    allowed_roles = models.JSONField(default=list)  # List of user roles that can use this template
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'report_templates'
        ordering = ['name']
    
    def __str__(self):
        return f"{self.name} ({self.get_template_type_display()})"


class ExportJob(models.Model):
    """
    Model to track report export jobs
    """
    EXPORT_FORMATS = (
        ('pdf', 'PDF'),
        ('excel', 'Excel'),
        ('csv', 'CSV'),
        ('json', 'JSON'),
    )
    
    EXPORT_STATUS = (
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    report_template = models.ForeignKey(ReportTemplate, on_delete=models.CASCADE, null=True, blank=True)
    
    # Export configuration
    export_format = models.CharField(max_length=10, choices=EXPORT_FORMATS)
    export_config = models.JSONField(default=dict)
    
    # Data filters
    date_from = models.DateTimeField(null=True, blank=True)
    date_to = models.DateTimeField(null=True, blank=True)
    filters = models.JSONField(default=dict)
    
    # Job status
    status = models.CharField(max_length=20, choices=EXPORT_STATUS, default='pending')
    progress = models.PositiveIntegerField(
        default=0,
        validators=[MinValueValidator(0), MaxValueValidator(100)]
    )
    
    # Results
    file_path = models.CharField(max_length=500, blank=True)
    file_size = models.PositiveIntegerField(null=True, blank=True)  # File size in bytes
    download_count = models.PositiveIntegerField(default=0)
    
    # Error handling
    error_message = models.TextField(blank=True)
    
    # Timing
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'export_jobs'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', 'status']),
            models.Index(fields=['status']),
        ]
    
    def __str__(self):
        return f"{self.export_format.upper()} export for {self.user.email} - {self.status}"
    
    @property
    def is_completed(self):
        return self.status == 'completed'
    
    @property
    def is_expired(self):
        if self.expires_at:
            from django.utils import timezone
            return timezone.now() > self.expires_at
        return False
    
    @property
    def file_size_human_readable(self):
        if self.file_size:
            for unit in ['B', 'KB', 'MB', 'GB']:
                if self.file_size < 1024.0:
                    return f"{self.file_size:.1f} {unit}"
                self.file_size /= 1024.0
            return f"{self.file_size:.1f} TB"
        return "Unknown"


class ScheduledReport(models.Model):
    """
    Model to store scheduled report configurations
    """
    FREQUENCY_CHOICES = (
        ('daily', 'Daily'),
        ('weekly', 'Weekly'),
        ('monthly', 'Monthly'),
        ('quarterly', 'Quarterly'),
    )
    
    DELIVERY_METHODS = (
        ('email', 'Email'),
        ('download_link', 'Download Link'),
        ('webhook', 'Webhook'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    report_template = models.ForeignKey(ReportTemplate, on_delete=models.CASCADE)
    
    # Schedule configuration
    name = models.CharField(max_length=100)
    description = models.TextField(blank=True)
    frequency = models.CharField(max_length=20, choices=FREQUENCY_CHOICES)
    
    # Timing
    start_date = models.DateField()
    end_date = models.DateField(null=True, blank=True)
    time_of_day = models.TimeField()
    timezone = models.CharField(max_length=50, default='UTC')
    
    # Delivery configuration
    delivery_method = models.CharField(max_length=20, choices=DELIVERY_METHODS)
    delivery_config = models.JSONField(default=dict)  # Email addresses, webhook URLs, etc.
    
    # Filters and parameters
    report_filters = models.JSONField(default=dict)
    export_format = models.CharField(max_length=10, choices=ExportJob.EXPORT_FORMATS, default='pdf')
    
    # Status
    is_active = models.BooleanField(default=True)
    last_run = models.DateTimeField(null=True, blank=True)
    next_run = models.DateTimeField(null=True, blank=True)
    run_count = models.PositiveIntegerField(default=0)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'scheduled_reports'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.frequency}"
    
    def calculate_next_run(self):
        """Calculate the next run time based on frequency"""
        from datetime import datetime, timedelta
        from django.utils import timezone
        
        if not self.last_run:
            # If never run, start from today
            base_date = timezone.now().date()
        else:
            base_date = self.last_run.date()
        
        if self.frequency == 'daily':
            next_date = base_date + timedelta(days=1)
        elif self.frequency == 'weekly':
            next_date = base_date + timedelta(weeks=1)
        elif self.frequency == 'monthly':
            # Add approximately 30 days for monthly
            next_date = base_date + timedelta(days=30)
        elif self.frequency == 'quarterly':
            # Add approximately 90 days for quarterly
            next_date = base_date + timedelta(days=90)
        else:
            next_date = base_date + timedelta(days=1)
        
        # Combine date with time
        next_datetime = timezone.datetime.combine(next_date, self.time_of_day)
        
        # Apply timezone
        if self.timezone != 'UTC':
            # This is a simplified approach; in production, use proper timezone handling
            pass
        
        return timezone.make_aware(next_datetime)


class ReportShare(models.Model):
    """
    Model to manage shared reports and access permissions
    """
    PERMISSION_LEVELS = (
        ('view', 'View Only'),
        ('download', 'View and Download'),
        ('comment', 'View, Download, and Comment'),
    )
    
    report = models.ForeignKey('ml_models.AnalysisReport', on_delete=models.CASCADE)
    shared_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name='shared_reports')
    shared_with = models.ForeignKey(User, on_delete=models.CASCADE, related_name='received_reports', null=True, blank=True)
    
    # Sharing configuration
    share_token = models.CharField(max_length=64, unique=True)  # For public sharing
    permission_level = models.CharField(max_length=20, choices=PERMISSION_LEVELS, default='view')
    
    # Access control
    is_public = models.BooleanField(default=False)
    requires_login = models.BooleanField(default=True)
    password_protected = models.BooleanField(default=False)
    access_password = models.CharField(max_length=100, blank=True)
    
    # Limitations
    max_views = models.PositiveIntegerField(null=True, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    
    # Usage tracking
    view_count = models.PositiveIntegerField(default=0)
    download_count = models.PositiveIntegerField(default=0)
    last_accessed = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'report_shares'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['share_token']),
            models.Index(fields=['shared_by']),
        ]
    
    def __str__(self):
        if self.shared_with:
            return f"Report shared with {self.shared_with.email}"
        else:
            return f"Public report share - {self.share_token}"
    
    @property
    def is_expired(self):
        if self.expires_at:
            from django.utils import timezone
            return timezone.now() > self.expires_at
        return False
    
    @property
    def is_view_limit_exceeded(self):
        if self.max_views:
            return self.view_count >= self.max_views
        return False


class ReportComment(models.Model):
    """
    Model to store comments on shared reports
    """
    report = models.ForeignKey('ml_models.AnalysisReport', on_delete=models.CASCADE, related_name='comments')
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    
    content = models.TextField()
    is_internal = models.BooleanField(default=False)  # Internal comments not visible to external users
    
    # Threading support
    parent_comment = models.ForeignKey('self', on_delete=models.CASCADE, null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'report_comments'
        ordering = ['created_at']
    
    def __str__(self):
        return f"Comment by {self.user.email} on {self.report.title}"
