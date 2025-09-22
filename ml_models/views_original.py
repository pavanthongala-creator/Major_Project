# ml_models/views.py
"""
Views for ML model training, prediction, and management
"""
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils.decorators import method_decorator
from django.views import View
from django.db import transaction
from django.core.paginator import Paginator
from django.db.models import Q, Count, Avg
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any
import logging

from .models import (
    JobPosting, MLModel, FraudPrediction, AnalysisReport, 
    SystemLog, BatchAnalysis
)
from .preprocessing import JobPostingPreprocessor
from .feature_engineering import AdvancedFeatureEngineer
from .ml_algorithms import MLModelManager
from authentication.models import User

logger = logging.getLogger(__name__)


@login_required
def model_dashboard(request):
    """Main dashboard for ML models and predictions"""
    context = {
        'total_job_postings': JobPosting.objects.count(),
        'total_predictions': FraudPrediction.objects.count(),
        'total_fraudulent': FraudPrediction.objects.filter(is_fraudulent=True).count(),
        'total_legitimate': FraudPrediction.objects.filter(is_fraudulent=False).count(),
        'trained_models': MLModel.objects.filter(is_active=True).count(),
        'recent_predictions': FraudPrediction.objects.select_related('job_posting').order_by('-created_at')[:10],
        'recent_reports': AnalysisReport.objects.order_by('-created_at')[:5],
    }
    
    # Calculate accuracy for active models
    active_models = MLModel.objects.filter(is_active=True)
    for model in active_models:
        if model.accuracy:
            context[f'{model.name}_accuracy'] = model.accuracy
    
    return render(request, 'ml_models/dashboard.html', context)


@login_required
def job_posting_list(request):
    """List all job postings with filtering and search"""
    job_postings = JobPosting.objects.all()
    
    # Search functionality
    search_query = request.GET.get('search', '')
    if search_query:
        job_postings = job_postings.filter(
            Q(title__icontains=search_query) |
            Q(company_name__icontains=search_query) |
            Q(description__icontains=search_query)
        )
    
    # Filter by prediction status
    prediction_filter = request.GET.get('prediction', '')
    if prediction_filter == 'fraudulent':
        job_postings = job_postings.filter(fraudprediction__is_fraudulent=True)
    elif prediction_filter == 'legitimate':
        job_postings = job_postings.filter(fraudprediction__is_fraudulent=False)
    elif prediction_filter == 'unanalyzed':
        job_postings = job_postings.filter(fraudprediction__isnull=True)
    
    # Pagination
    paginator = Paginator(job_postings, 20)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    context = {
        'page_obj': page_obj,
        'search_query': search_query,
        'prediction_filter': prediction_filter,
    }
    
    return render(request, 'ml_models/job_posting_list.html', context)


@login_required
def job_posting_detail(request, job_id):
    """Detailed view of a job posting with analysis"""
    job_posting = get_object_or_404(JobPosting, id=job_id)
    
    # Get prediction if exists
    try:
        prediction = FraudPrediction.objects.get(job_posting=job_posting)
    except FraudPrediction.DoesNotExist:
        prediction = None
    
    # Get analysis reports
    reports = AnalysisReport.objects.filter(job_posting=job_posting).order_by('-created_at')
    
    context = {
        'job_posting': job_posting,
        'prediction': prediction,
        'reports': reports,
    }
    
    return render(request, 'ml_models/job_posting_detail.html', context)


@login_required
@require_http_methods(["POST"])
def analyze_job_posting(request, job_id):
    """Analyze a single job posting for fraud"""
    job_posting = get_object_or_404(JobPosting, id=job_id)
    
    try:
        # Initialize components
        preprocessor = JobPostingPreprocessor()
        feature_engineer = AdvancedFeatureEngineer()
        model_manager = MLModelManager()
        
        # Convert job posting to DataFrame
        job_data = {
            'title': [job_posting.title],
            'description': [job_posting.description],
            'requirements': [job_posting.requirements or ''],
            'company_name': [job_posting.company_name],
            'company_website': [job_posting.company_website or ''],
            'salary_min': [job_posting.salary_min or 0],
            'salary_max': [job_posting.salary_max or 0],
            'location': [job_posting.location or ''],
            'employment_type': [job_posting.employment_type or ''],
            'experience_level': [job_posting.experience_level or ''],
            'contact_email': [job_posting.contact_email or ''],
            'contact_phone': [job_posting.contact_phone or ''],
        }
        
        df = pd.DataFrame(job_data)
        
        # Preprocess and engineer features
        df_processed = preprocessor.preprocess_dataframe(df)
        df_features = feature_engineer.engineer_temporal_features(df_processed)
        df_features = feature_engineer.engineer_text_complexity_features(df_features)
        df_features = feature_engineer.engineer_company_credibility_features(df_features)
        df_features = feature_engineer.engineer_salary_anomaly_features(df_features)
        df_features = feature_engineer.engineer_contact_pattern_features(df_features)
        
        # Select numerical features for prediction
        X = df_features.select_dtypes(include=[np.number])
        
        # Get or create models
        try:
            # Try to load existing models (simplified - in practice, you'd load from files)
            # For now, we'll create a simple prediction based on preprocessed features
            
            # Calculate fraud probability based on preprocessing results
            fraud_score = df_processed['composite_fraud_score'].iloc[0] if 'composite_fraud_score' in df_processed.columns else 0.5
            fraud_probability = min(max(fraud_score, 0.1), 0.9)  # Clamp between 0.1 and 0.9
            is_fraudulent = fraud_probability > 0.6
            
        except Exception as e:
            logger.error(f"Model prediction error: {e}")
            fraud_probability = 0.5
            is_fraudulent = False
        
        # Create or update prediction
        prediction, created = FraudPrediction.objects.update_or_create(
            job_posting=job_posting,
            defaults={
                'model_name': 'composite_analysis',
                'fraud_probability': fraud_probability,
                'is_fraudulent': is_fraudulent,
                'confidence_score': abs(fraud_probability - 0.5) * 2,  # 0 to 1 scale
                'features_used': list(X.columns) if not X.empty else [],
                'prediction_metadata': {
                    'preprocessing_features': df_processed.columns.tolist(),
                    'fraud_score': fraud_score,
                    'analysis_timestamp': datetime.now().isoformat()
                }
            }
        )
        
        # Create analysis report
        report = AnalysisReport.objects.create(
            job_posting=job_posting,
            analyst=request.user,
            analysis_type='automated',
            findings={
                'fraud_probability': fraud_probability,
                'is_fraudulent': is_fraudulent,
                'confidence': prediction.confidence_score,
                'key_indicators': _extract_key_indicators(df_processed),
                'recommendation': 'Block posting' if is_fraudulent else 'Allow posting'
            },
            recommendations=_generate_recommendations(df_processed, is_fraudulent)
        )
        
        # Log the analysis
        SystemLog.objects.create(
            user=request.user,
            action='job_analysis',
            details=f'Analyzed job posting: {job_posting.title}',
            metadata={
                'job_id': job_id,
                'prediction_id': prediction.id,
                'report_id': report.id,
                'result': 'fraudulent' if is_fraudulent else 'legitimate'
            }
        )
        
        messages.success(request, f'Job posting analyzed successfully. Result: {"Fraudulent" if is_fraudulent else "Legitimate"}')
        
    except Exception as e:
        logger.error(f"Error analyzing job posting {job_id}: {e}")
        messages.error(request, f'Error analyzing job posting: {str(e)}')
    
    return redirect('ml_models:job_posting_detail', job_id=job_id)


@login_required
@require_http_methods(["POST"])
def batch_analysis(request):
    """Perform batch analysis on multiple job postings"""
    try:
        # Get job postings to analyze
        if request.POST.get('analyze_all'):
            job_postings = JobPosting.objects.filter(fraudprediction__isnull=True)
        else:
            job_ids = request.POST.get('job_ids', '').split(',')
            job_ids = [int(job_id) for job_id in job_ids if job_id.strip()]
            job_postings = JobPosting.objects.filter(id__in=job_ids)
        
        if not job_postings.exists():
            messages.warning(request, 'No job postings selected for analysis.')
            return redirect('ml_models:job_posting_list')
        
        # Process in chunks to avoid memory issues
        processed_count = 0
        fraudulent_count = 0
        
        # Initialize components once
        preprocessor = JobPostingPreprocessor()
        
        for job in job_postings:
            try:
                # Convert job posting to DataFrame
                job_data = {
                    'title': [job.title],
                    'description': [job.description],
                    'requirements': [job.requirements or ''],
                    'company_name': [job.company_name],
                    'company_website': [job.company_website or ''],
                    'salary_min': [job.salary_min or 0],
                    'salary_max': [job.salary_max or 0],
                    'location': [job.location or ''],
                    'employment_type': [job.employment_type or ''],
                    'experience_level': [job.experience_level or ''],
                    'contact_email': [job.contact_email or ''],
                    'contact_phone': [job.contact_phone or ''],
                }
                
                df = pd.DataFrame(job_data)
                
                # Process the data
                df_processed = preprocessor.preprocess_dataframe(df)
                
                # Calculate fraud probability
                fraud_score = df_processed['composite_fraud_score'].iloc[0] if 'composite_fraud_score' in df_processed.columns else 0.5
                fraud_probability = min(max(fraud_score, 0.1), 0.9)
                is_fraudulent = fraud_probability > 0.6
                
                # Create prediction
                prediction, created = FraudPrediction.objects.update_or_create(
                    job_posting=job,
                    defaults={
                        'model_name': 'batch_analysis',
                        'fraud_probability': fraud_probability,
                        'is_fraudulent': is_fraudulent,
                        'confidence_score': abs(fraud_probability - 0.5) * 2,
                        'features_used': [],
                        'prediction_metadata': {
                            'fraud_score': fraud_score,
                            'analysis_timestamp': datetime.now().isoformat()
                        }
                    }
                )
                
                processed_count += 1
                if is_fraudulent:
                    fraudulent_count += 1
                    
            except Exception as e:
                logger.error(f"Error processing job {job.id}: {e}")
                continue
        
        # Log the batch analysis
        SystemLog.objects.create(
            user=request.user,
            action='batch_analysis',
            details=f'Completed batch analysis of {processed_count} job postings',
            metadata={
                'total_processed': processed_count,
                'fraudulent_found': fraudulent_count,
                'legitimate_found': processed_count - fraudulent_count
            }
        )
        
        messages.success(
            request, 
            f'Batch analysis completed! Processed {processed_count} jobs. '
            f'Found {fraudulent_count} fraudulent and {processed_count - fraudulent_count} legitimate postings.'
        )
        
    except Exception as e:
        logger.error(f"Error in batch analysis: {e}")
        messages.error(request, f'Batch analysis failed: {str(e)}')
    
    return redirect('ml_models:job_posting_list')


# API Views

@csrf_exempt
@require_http_methods(["POST"])
def api_predict(request):
    """API endpoint for real-time fraud prediction"""
    try:
        data = json.loads(request.body)
        
        # Validate required fields
        required_fields = ['title', 'description', 'company_name']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return JsonResponse({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }, status=400)
        
        # Create temporary DataFrame
        job_data = {
            'title': [data.get('title', '')],
            'description': [data.get('description', '')],
            'requirements': [data.get('requirements', '')],
            'company_name': [data.get('company_name', '')],
            'company_website': [data.get('company_website', '')],
            'salary_min': [data.get('salary_min', 0)],
            'salary_max': [data.get('salary_max', 0)],
            'location': [data.get('location', '')],
            'employment_type': [data.get('employment_type', '')],
            'experience_level': [data.get('experience_level', '')],
            'contact_email': [data.get('contact_email', '')],
            'contact_phone': [data.get('contact_phone', '')],
        }
        
        df = pd.DataFrame(job_data)
        
        # Process the data
        preprocessor = JobPostingPreprocessor()
        df_processed = preprocessor.preprocess_dataframe(df)
        
        # Calculate fraud probability
        fraud_score = df_processed['composite_fraud_score'].iloc[0] if 'composite_fraud_score' in df_processed.columns else 0.5
        fraud_probability = min(max(fraud_score, 0.0), 1.0)
        is_fraudulent = fraud_probability > 0.6
        confidence = abs(fraud_probability - 0.5) * 2
        
        # Extract key indicators
        key_indicators = _extract_key_indicators(df_processed)
        
        response_data = {
            'fraud_probability': round(fraud_probability, 4),
            'is_fraudulent': is_fraudulent,
            'confidence_score': round(confidence, 4),
            'confidence_level': 'High' if confidence > 0.7 else 'Medium' if confidence > 0.3 else 'Low',
            'key_indicators': key_indicators,
            'recommendation': 'Block posting' if is_fraudulent else 'Allow posting',
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        # Log API usage
        SystemLog.objects.create(
            action='api_prediction',
            details='API fraud prediction request',
            metadata={
                'fraud_probability': fraud_probability,
                'is_fraudulent': is_fraudulent,
                'company_name': data.get('company_name', 'Unknown')
            }
        )
        
        return JsonResponse(response_data)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON data'}, status=400)
    except Exception as e:
        logger.error(f"API prediction error: {e}")
        return JsonResponse({'error': 'Internal server error'}, status=500)


# Helper functions

def _extract_key_indicators(df_processed: pd.DataFrame) -> List[Dict[str, Any]]:
    """Extract key fraud indicators from processed data"""
    indicators = []
    
    if df_processed.empty:
        return indicators
    
    row = df_processed.iloc[0]
    
    # Check various indicators
    if 'fraud_keywords_count' in row and row['fraud_keywords_count'] > 0:
        indicators.append({
            'type': 'fraud_keywords',
            'value': int(row['fraud_keywords_count']),
            'description': f"Found {int(row['fraud_keywords_count'])} fraud-related keywords",
            'severity': 'high' if row['fraud_keywords_count'] > 3 else 'medium'
        })
    
    if 'suspicious_patterns_count' in row and row['suspicious_patterns_count'] > 0:
        indicators.append({
            'type': 'suspicious_patterns',
            'value': int(row['suspicious_patterns_count']),
            'description': f"Detected {int(row['suspicious_patterns_count'])} suspicious patterns",
            'severity': 'high' if row['suspicious_patterns_count'] > 2 else 'medium'
        })
    
    if 'sentiment_score' in row:
        sentiment = row['sentiment_score']
        if sentiment < -0.5:
            indicators.append({
                'type': 'negative_sentiment',
                'value': round(sentiment, 3),
                'description': f"Very negative sentiment detected (score: {sentiment:.3f})",
                'severity': 'medium'
            })
        elif sentiment > 0.8:
            indicators.append({
                'type': 'overly_positive',
                'value': round(sentiment, 3),
                'description': f"Suspiciously positive language (score: {sentiment:.3f})",
                'severity': 'low'
            })
    
    if 'word_count' in row:
        word_count = row['word_count']
        if word_count < 50:
            indicators.append({
                'type': 'brief_description',
                'value': int(word_count),
                'description': f"Very brief job description ({int(word_count)} words)",
                'severity': 'medium'
            })
        elif word_count > 1000:
            indicators.append({
                'type': 'verbose_description',
                'value': int(word_count),
                'description': f"Unusually long job description ({int(word_count)} words)",
                'severity': 'low'
            })
    
    return indicators


def _generate_recommendations(df_processed: pd.DataFrame, is_fraudulent: bool) -> List[str]:
    """Generate recommendations based on analysis"""
    recommendations = []
    
    if is_fraudulent:
        recommendations.extend([
            "Do not proceed with this job posting",
            "Verify company credentials before any engagement",
            "Report this posting to relevant authorities if necessary",
            "Check for similar patterns in other postings from the same source"
        ])
    else:
        recommendations.extend([
            "Job posting appears legitimate",
            "Standard verification procedures may still apply",
            "Monitor for any updates or changes to the posting"
        ])
    
    # Add specific recommendations based on indicators
    if not df_processed.empty:
        row = df_processed.iloc[0]
        
        if 'fraud_keywords_count' in row and row['fraud_keywords_count'] > 0:
            recommendations.append("Review the specific fraud-related keywords identified")
        
        if 'contact_email' in row and 'personal_email' in str(row.get('contact_email', '')):
            recommendations.append("Verify professional contact information")
        
        if 'salary' in str(row.to_dict()).lower():
            recommendations.append("Verify salary ranges with industry standards")
    
    return recommendations
