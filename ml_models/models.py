# ml_models/models.py
from django.db import models
from django.contrib.auth import get_user_model
from django.core.validators import MinValueValidator, MaxValueValidator
import json

User = get_user_model()


class JobPosting(models.Model):
    """
    Model to store job posting information for analysis
    """
    EMPLOYMENT_TYPES = (
        ('full_time', 'Full Time'),
        ('part_time', 'Part Time'),
        ('contract', 'Contract'),
        ('internship', 'Internship'),
        ('temporary', 'Temporary'),
        ('freelance', 'Freelance'),
    )
    
    EXPERIENCE_LEVELS = (
        ('entry', 'Entry Level'),
        ('mid', 'Mid Level'),
        ('senior', 'Senior Level'),
        ('executive', 'Executive'),
    )
    
    # Basic job information
    title = models.CharField(max_length=200)
    company_name = models.CharField(max_length=100)
    location = models.CharField(max_length=100)
    description = models.TextField()
    requirements = models.TextField(blank=True)
    
    # Job details
    employment_type = models.CharField(max_length=20, choices=EMPLOYMENT_TYPES)
    experience_level = models.CharField(max_length=20, choices=EXPERIENCE_LEVELS)
    salary_min = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    salary_max = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    currency = models.CharField(max_length=3, default='USD')
    
    # Contact and application information
    contact_email = models.EmailField(blank=True)
    contact_phone = models.CharField(max_length=20, blank=True)
    application_url = models.URLField(blank=True)
    company_website = models.URLField(blank=True)
    
    # Additional metadata
    posted_date = models.DateTimeField(null=True, blank=True)
    deadline = models.DateTimeField(null=True, blank=True)
    remote_work = models.BooleanField(default=False)
    benefits = models.TextField(blank=True)
    skills_required = models.JSONField(default=list, blank=True)
    
    # Analysis metadata
    submitted_by = models.ForeignKey(User, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_analyzed = models.BooleanField(default=False)
    
    class Meta:
        db_table = 'job_postings'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['company_name']),
            models.Index(fields=['location']),
            models.Index(fields=['employment_type']),
            models.Index(fields=['is_analyzed']),
            models.Index(fields=['created_at']),
        ]
    
    def __str__(self):
        return f"{self.title} at {self.company_name}"
    
    @property
    def salary_range(self):
        if self.salary_min and self.salary_max:
            return f"{self.currency} {self.salary_min:,.0f} - {self.salary_max:,.0f}"
        elif self.salary_min:
            return f"{self.currency} {self.salary_min:,.0f}+"
        return "Not specified"


class MLModel(models.Model):
    """
    Model to store information about trained ML models
    """
    MODEL_TYPES = (
        ('random_forest', 'Random Forest'),
        ('svm', 'Support Vector Machine'),
        ('logistic_regression', 'Logistic Regression'),
        ('naive_bayes', 'Naive Bayes'),
    )
    
    name = models.CharField(max_length=100)
    model_type = models.CharField(max_length=30, choices=MODEL_TYPES)
    version = models.CharField(max_length=20)
    file_path = models.CharField(max_length=500)  # Path to saved model file
    
    # Model performance metrics
    accuracy = models.FloatField(validators=[MinValueValidator(0.0), MaxValueValidator(1.0)])
    precision = models.FloatField(validators=[MinValueValidator(0.0), MaxValueValidator(1.0)])
    recall = models.FloatField(validators=[MinValueValidator(0.0), MaxValueValidator(1.0)])
    f1_score = models.FloatField(validators=[MinValueValidator(0.0), MaxValueValidator(1.0)])
    
    # Training information
    training_dataset_size = models.PositiveIntegerField()
    training_date = models.DateTimeField()
    hyperparameters = models.JSONField(default=dict)
    
    # Model status
    is_active = models.BooleanField(default=False)
    is_production = models.BooleanField(default=False)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'ml_models'
        ordering = ['-created_at']
        unique_together = ['model_type', 'version']
    
    def __str__(self):
        return f"{self.get_model_type_display()} v{self.version} ({self.accuracy:.1%})"


class FraudPrediction(models.Model):
    """
    Model to store fraud detection predictions
    """
    PREDICTION_STATUS = (
        ('legitimate', 'Legitimate'),
        ('suspicious', 'Suspicious'),
        ('fraudulent', 'Fraudulent'),
    )
    
    job_posting = models.ForeignKey(JobPosting, on_delete=models.CASCADE, related_name='predictions')
    ml_model = models.ForeignKey(MLModel, on_delete=models.CASCADE)
    
    # Prediction results
    prediction = models.CharField(max_length=20, choices=PREDICTION_STATUS)
    confidence_score = models.FloatField(
        validators=[MinValueValidator(0.0), MaxValueValidator(1.0)],
        help_text="Confidence score between 0 and 1"
    )
    
    # Individual model predictions (for ensemble voting)
    model_predictions = models.JSONField(default=dict, help_text="Individual predictions from each model")
    
    # Feature scores and explanations
    feature_scores = models.JSONField(default=dict, help_text="Feature importance scores")
    fraud_indicators = models.JSONField(default=list, help_text="Specific fraud indicators found")
    
    # Processing metadata
    processing_time = models.FloatField(help_text="Time taken for prediction in seconds")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'fraud_predictions'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['prediction']),
            models.Index(fields=['confidence_score']),
            models.Index(fields=['created_at']),
        ]
    
    def __str__(self):
        return f"{self.job_posting.title} - {self.prediction} ({self.confidence_score:.1%})"
    
    @property
    def confidence_level(self):
        if self.confidence_score >= 0.8:
            return 'high'
        elif self.confidence_score >= 0.6:
            return 'medium'
        else:
            return 'low'
    
    @property
    def risk_level(self):
        if self.prediction == 'fraudulent' and self.confidence_score >= 0.8:
            return 'high_risk'
        elif self.prediction in ['fraudulent', 'suspicious'] and self.confidence_score >= 0.6:
            return 'medium_risk'
        else:
            return 'low_risk'


class AnalysisReport(models.Model):
    """
    Model to store detailed analysis reports
    """
    REPORT_TYPES = (
        ('single', 'Single Job Analysis'),
        ('batch', 'Batch Analysis'),
        ('company', 'Company Analysis'),
        ('trend', 'Trend Analysis'),
    )
    
    title = models.CharField(max_length=200)
    report_type = models.CharField(max_length=20, choices=REPORT_TYPES)
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    
    # Report content
    summary = models.TextField()
    detailed_analysis = models.JSONField(default=dict)
    recommendations = models.JSONField(default=list)
    
    # Statistics
    total_jobs_analyzed = models.PositiveIntegerField(default=0)
    fraudulent_count = models.PositiveIntegerField(default=0)
    suspicious_count = models.PositiveIntegerField(default=0)
    legitimate_count = models.PositiveIntegerField(default=0)
    
    # Related data
    job_postings = models.ManyToManyField(JobPosting, blank=True)
    predictions = models.ManyToManyField(FraudPrediction, blank=True)
    
    # File exports
    pdf_file = models.FileField(upload_to='reports/pdf/', blank=True, null=True)
    excel_file = models.FileField(upload_to='reports/excel/', blank=True, null=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'analysis_reports'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.title} - {self.get_report_type_display()}"
    
    @property
    def fraud_percentage(self):
        if self.total_jobs_analyzed > 0:
            return (self.fraudulent_count / self.total_jobs_analyzed) * 100
        return 0
    
    @property
    def risk_summary(self):
        total = self.total_jobs_analyzed
        if total == 0:
            return "No jobs analyzed"
        
        fraud_rate = (self.fraudulent_count / total) * 100
        if fraud_rate >= 30:
            return "High Risk Environment"
        elif fraud_rate >= 15:
            return "Medium Risk Environment"
        else:
            return "Low Risk Environment"


class SystemLog(models.Model):
    """
    Model to store system logs and audit trail
    """
    LOG_LEVELS = (
        ('debug', 'Debug'),
        ('info', 'Info'),
        ('warning', 'Warning'),
        ('error', 'Error'),
        ('critical', 'Critical'),
    )
    
    LOG_CATEGORIES = (
        ('authentication', 'Authentication'),
        ('ml_prediction', 'ML Prediction'),
        ('data_processing', 'Data Processing'),
        ('system', 'System'),
        ('security', 'Security'),
        ('performance', 'Performance'),
    )
    
    level = models.CharField(max_length=20, choices=LOG_LEVELS)
    category = models.CharField(max_length=30, choices=LOG_CATEGORIES)
    message = models.TextField()
    details = models.JSONField(default=dict, blank=True)
    
    # Context information
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.TextField(blank=True)
    
    # Related objects (optional)
    job_posting = models.ForeignKey(JobPosting, on_delete=models.SET_NULL, null=True, blank=True)
    prediction = models.ForeignKey(FraudPrediction, on_delete=models.SET_NULL, null=True, blank=True)
    
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'system_logs'
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['level']),
            models.Index(fields=['category']),
            models.Index(fields=['timestamp']),
            models.Index(fields=['user']),
        ]
    
    def __str__(self):
        return f"{self.level.upper()} - {self.category} - {self.timestamp}"


class BatchAnalysis(models.Model):
    """
    Model to track batch analysis jobs
    """
    STATUS_CHOICES = (
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    )
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    job_postings = models.ManyToManyField(JobPosting)
    
    # Batch information
    total_jobs = models.PositiveIntegerField()
    processed_jobs = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    
    # Results
    results_summary = models.JSONField(default=dict)
    error_log = models.TextField(blank=True)
    
    # Timing
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'batch_analyses'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Batch {self.id} - {self.total_jobs} jobs ({self.status})"
    
    @property
    def progress_percentage(self):
        if self.total_jobs > 0:
            return (self.processed_jobs / self.total_jobs) * 100
        return 0


class TrainingDataset(models.Model):
    """
    Model to store uploaded training datasets
    """
    name = models.CharField(max_length=200)
    file = models.FileField(upload_to='datasets/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    total_records = models.IntegerField(default=0)
    fraud_records = models.IntegerField(default=0)
    legitimate_records = models.IntegerField(default=0)
    is_processed = models.BooleanField(default=False)
    processing_status = models.CharField(max_length=50, default='pending')
    error_message = models.TextField(blank=True, null=True)
    
    class Meta:
        ordering = ['-uploaded_at']
    
    def __str__(self):
        return f"{self.name} - {self.total_records} records"
    
    @property
    def fraud_percentage(self):
        if self.total_records > 0:
            return (self.fraud_records / self.total_records) * 100
        return 0


class TrainedModel(models.Model):
    """
    Model to store trained ML models from uploaded datasets
    """
    name = models.CharField(max_length=200)
    model_file = models.FileField(upload_to='models/')
    training_dataset = models.ForeignKey(TrainingDataset, on_delete=models.CASCADE)
    algorithm = models.CharField(max_length=100)  # e.g., 'Random Forest', 'SVM', 'Naive Bayes'
    accuracy = models.FloatField(validators=[MinValueValidator(0), MaxValueValidator(1)])
    precision = models.FloatField(validators=[MinValueValidator(0), MaxValueValidator(1)])
    recall = models.FloatField(validators=[MinValueValidator(0), MaxValueValidator(1)])
    f1_score = models.FloatField(validators=[MinValueValidator(0), MaxValueValidator(1)])
    training_time = models.FloatField()  # in seconds
    created_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=False)  # Only one model can be active
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.algorithm} ({self.accuracy:.2%} accuracy)"


class JobAnalysisResult(models.Model):
    """
    Model to store real-time job analysis results
    """
    job_title = models.CharField(max_length=500)
    company_name = models.CharField(max_length=300)
    job_description = models.TextField()
    location = models.CharField(max_length=200, blank=True)
    salary = models.CharField(max_length=100, blank=True)
    
    # Analysis Results
    prediction = models.CharField(max_length=20)  # 'FRAUD' or 'LEGITIMATE'
    confidence = models.FloatField(validators=[MinValueValidator(0), MaxValueValidator(1)])
    fraud_score = models.IntegerField(default=0)
    risk_level = models.CharField(max_length=50)
    detected_keywords = models.JSONField(default=list)
    warning_flags = models.JSONField(default=list)
    
    # Model Information
    model_used = models.ForeignKey(TrainedModel, on_delete=models.SET_NULL, null=True, blank=True)
    analysis_method = models.CharField(max_length=50, default='rule_based')  # 'rule_based' or 'ml_model'
    
    # Metadata
    analyzed_at = models.DateTimeField(auto_now_add=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.TextField(blank=True, null=True)
    
    class Meta:
        ordering = ['-analyzed_at']
    
    def __str__(self):
        return f"{self.job_title} - {self.prediction} ({self.confidence:.2%})"
    
    @property
    def is_fraud(self):
        return self.prediction == 'FRAUD'
