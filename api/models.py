# api/models.py
from django.db import models
from django.contrib.auth import get_user_model
from django.utils import timezone

User = get_user_model()


class APIKey(models.Model):
    """
    Model to manage API keys for external integrations
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length=100, help_text="Descriptive name for the API key")
    key = models.CharField(max_length=64, unique=True)
    
    # Permissions
    can_analyze = models.BooleanField(default=True)
    can_batch_analyze = models.BooleanField(default=False)
    can_view_reports = models.BooleanField(default=True)
    can_export_data = models.BooleanField(default=False)
    
    # Rate limiting
    requests_per_minute = models.PositiveIntegerField(default=60)
    requests_per_day = models.PositiveIntegerField(default=1000)
    
    # Usage tracking
    total_requests = models.PositiveIntegerField(default=0)
    last_used = models.DateTimeField(null=True, blank=True)
    
    # Status
    is_active = models.BooleanField(default=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'api_keys'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.user.email}"
    
    @property
    def is_expired(self):
        if self.expires_at:
            return timezone.now() > self.expires_at
        return False
    
    def increment_usage(self):
        self.total_requests += 1
        self.last_used = timezone.now()
        self.save(update_fields=['total_requests', 'last_used'])


class APIRequest(models.Model):
    """
    Model to log API requests for monitoring and analytics
    """
    REQUEST_METHODS = (
        ('GET', 'GET'),
        ('POST', 'POST'),
        ('PUT', 'PUT'),
        ('PATCH', 'PATCH'),
        ('DELETE', 'DELETE'),
    )
    
    api_key = models.ForeignKey(APIKey, on_delete=models.CASCADE, null=True, blank=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    
    # Request details
    endpoint = models.CharField(max_length=255)
    method = models.CharField(max_length=10, choices=REQUEST_METHODS)
    ip_address = models.GenericIPAddressField()
    user_agent = models.TextField(blank=True)
    
    # Request/Response data
    request_data = models.JSONField(default=dict, blank=True)
    response_status = models.PositiveIntegerField()
    response_data = models.JSONField(default=dict, blank=True)
    
    # Performance metrics
    processing_time = models.FloatField(help_text="Request processing time in seconds")
    
    # Metadata
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'api_requests'
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['api_key', 'timestamp']),
            models.Index(fields=['endpoint']),
            models.Index(fields=['response_status']),
        ]
    
    def __str__(self):
        return f"{self.method} {self.endpoint} - {self.response_status}"


class WebhookEndpoint(models.Model):
    """
    Model to store webhook endpoints for real-time notifications
    """
    EVENT_TYPES = (
        ('fraud_detected', 'Fraud Detected'),
        ('analysis_completed', 'Analysis Completed'),
        ('batch_completed', 'Batch Analysis Completed'),
        ('high_risk_pattern', 'High Risk Pattern Detected'),
        ('system_alert', 'System Alert'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length=100)
    url = models.URLField()
    secret = models.CharField(max_length=64, help_text="Secret for webhook signature verification")
    
    # Event configuration
    event_types = models.JSONField(default=list, help_text="List of event types to send")
    
    # Filtering
    min_confidence_score = models.FloatField(
        default=0.7,
        help_text="Minimum confidence score to trigger webhook"
    )
    
    # Status and reliability
    is_active = models.BooleanField(default=True)
    retry_count = models.PositiveIntegerField(default=3)
    timeout_seconds = models.PositiveIntegerField(default=30)
    
    # Statistics
    total_sent = models.PositiveIntegerField(default=0)
    total_failed = models.PositiveIntegerField(default=0)
    last_sent = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'webhook_endpoints'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.url}"
    
    @property
    def success_rate(self):
        total = self.total_sent
        if total > 0:
            return ((total - self.total_failed) / total) * 100
        return 0


class WebhookDelivery(models.Model):
    """
    Model to track webhook delivery attempts
    """
    DELIVERY_STATUS = (
        ('pending', 'Pending'),
        ('sent', 'Sent'),
        ('failed', 'Failed'),
        ('retrying', 'Retrying'),
    )
    
    webhook_endpoint = models.ForeignKey(WebhookEndpoint, on_delete=models.CASCADE)
    event_type = models.CharField(max_length=30)
    payload = models.JSONField()
    
    # Delivery details
    status = models.CharField(max_length=20, choices=DELIVERY_STATUS, default='pending')
    response_status = models.PositiveIntegerField(null=True, blank=True)
    response_body = models.TextField(blank=True)
    
    # Retry information
    attempt_count = models.PositiveIntegerField(default=0)
    max_attempts = models.PositiveIntegerField(default=3)
    next_retry = models.DateTimeField(null=True, blank=True)
    
    # Timing
    created_at = models.DateTimeField(auto_now_add=True)
    sent_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        db_table = 'webhook_deliveries'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.event_type} to {self.webhook_endpoint.name} - {self.status}"


class RateLimitRecord(models.Model):
    """
    Model to track rate limiting for API usage
    """
    LIMIT_TYPES = (
        ('minute', 'Per Minute'),
        ('hour', 'Per Hour'),
        ('day', 'Per Day'),
    )
    
    api_key = models.ForeignKey(APIKey, on_delete=models.CASCADE)
    limit_type = models.CharField(max_length=10, choices=LIMIT_TYPES)
    
    # Tracking
    request_count = models.PositiveIntegerField(default=0)
    window_start = models.DateTimeField()
    window_end = models.DateTimeField()
    
    # Status
    is_exceeded = models.BooleanField(default=False)
    reset_at = models.DateTimeField()
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'rate_limit_records'
        unique_together = ['api_key', 'limit_type', 'window_start']
        indexes = [
            models.Index(fields=['api_key', 'window_start']),
        ]
    
    def __str__(self):
        return f"{self.api_key.name} - {self.limit_type} ({self.request_count})"
