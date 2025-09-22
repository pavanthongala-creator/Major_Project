# ml_models/ml_views.py
"""
Enhanced views integrating real ML-based fraud detection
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
from datetime import datetime, timedelta
from typing import Dict, List, Any
import logging

from .models import (
    JobPosting, MLModel, FraudPrediction, AnalysisReport, 
    SystemLog, BatchAnalysis
)
from .real_time_predictor import get_predictor
from .ml_trainer import JobFraudMLTrainer
from .dataset_manager import JobFraudDatasetManager
from authentication.models import User

logger = logging.getLogger(__name__)

@login_required
def ml_dashboard(request):
    """
    Enhanced ML dashboard with real model information
    """
    try:
        predictor = get_predictor()
        trainer = JobFraudMLTrainer()
        
        # Get model information
        model_info = predictor.get_model_info()
        
        # Get recent predictions
        recent_predictions = FraudPrediction.objects.select_related('job_posting').order_by('-created_at')[:10]
        
        # Calculate statistics
        total_predictions = FraudPrediction.objects.count()
        fraudulent_count = FraudPrediction.objects.filter(prediction='fraudulent').count()
        legitimate_count = FraudPrediction.objects.filter(prediction='legitimate').count()
        suspicious_count = FraudPrediction.objects.filter(prediction='suspicious').count()
        
        # Get model performance metrics
        active_models = MLModel.objects.filter(is_active=True).order_by('-f1_score')
        
        context = {
            'total_job_postings': JobPosting.objects.count(),
            'total_predictions': total_predictions,
            'fraudulent_count': fraudulent_count,
            'legitimate_count': legitimate_count,
            'suspicious_count': suspicious_count,
            'fraud_rate': (fraudulent_count / max(total_predictions, 1)) * 100,
            'model_info': model_info,
            'active_models': active_models,
            'recent_predictions': recent_predictions,
            'recent_reports': AnalysisReport.objects.order_by('-created_at')[:5],
        }
        
        return render(request, 'ml_models/ml_dashboard.html', context)
        
    except Exception as e:
        logger.error(f"Error in ML dashboard: {str(e)}")
        messages.error(request, f'Error loading ML dashboard: {str(e)}')
        return render(request, 'ml_models/ml_dashboard.html', {'error': str(e)})

@login_required
def analyze_job_posting_ml(request, job_id):
    """
    Analyze job posting using real ML models
    """
    job_posting = get_object_or_404(JobPosting, id=job_id)
    
    if request.method == 'POST':
        try:
            # Prepare job data for ML prediction
            job_data = {
                'title': job_posting.title,
                'description': job_posting.description,
                'company_name': job_posting.company_name,
                'location': job_posting.location,
                'salary_min': job_posting.salary_min,
                'salary_max': job_posting.salary_max,
                'requirements': job_posting.requirements,
                'benefits': job_posting.benefits,
                'employment_type': job_posting.employment_type,
                'experience_level': job_posting.experience_level,
                'contact_email': job_posting.contact_email,
                'contact_phone': job_posting.contact_phone,
                'remote_work': job_posting.remote_work,
                'posted_date': job_posting.posted_date,
                'deadline': job_posting.deadline,
            }
            
            # Get ML prediction
            predictor = get_predictor()
            ml_result = predictor.predict_fraud(job_data)
            
            # Get or create ML model record
            best_model = MLModel.objects.filter(is_active=True).order_by('-f1_score').first()
            
            if not best_model:
                # Train models if none exist
                trainer = JobFraudMLTrainer()
                trainer.train_all_models()
                best_model = MLModel.objects.filter(is_active=True).order_by('-f1_score').first()
            
            # Create or update prediction record
            prediction, created = FraudPrediction.objects.get_or_create(
                job_posting=job_posting,
                defaults={
                    'ml_model': best_model,
                    'prediction': ml_result['prediction_label'],
                    'confidence_score': ml_result['confidence_score'],
                    'model_predictions': ml_result['model_predictions'],
                    'feature_scores': ml_result.get('feature_scores', {}),
                    'fraud_indicators': ml_result['explanation']['risk_factors'],
                    'processing_time': ml_result['processing_time']
                }
            )
            
            if not created:
                # Update existing prediction
                prediction.prediction = ml_result['prediction_label']
                prediction.confidence_score = ml_result['confidence_score']
                prediction.model_predictions = ml_result['model_predictions']
                prediction.fraud_indicators = ml_result['explanation']['risk_factors']
                prediction.processing_time = ml_result['processing_time']
                prediction.save()
            
            # Mark job as analyzed
            job_posting.is_analyzed = True
            job_posting.save()
            
            # Create analysis report
            report_content = f"""
ML-Based Fraud Analysis Report
=============================
Job Title: {job_posting.title}
Company: {job_posting.company_name}
Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Prediction Results:
- Fraud Probability: {ml_result['fraud_probability']:.1%}
- Confidence Score: {ml_result['confidence_score']:.1%}
- Risk Level: {ml_result['risk_level'].title()}
- Final Verdict: {ml_result['prediction_label'].title()}

Model Consensus:
{ml_result['explanation']['model_consensus']}

Risk Factors Identified:
{chr(10).join(f"• {factor}" for factor in ml_result['explanation']['risk_factors'])}

Positive Indicators:
{chr(10).join(f"• {indicator}" for indicator in ml_result['explanation']['positive_indicators'])}

Recommendation: {ml_result['explanation']['recommendation']}

Processing Time: {ml_result['processing_time']:.3f} seconds
"""
            
            AnalysisReport.objects.create(
                report_type='single',
                title=f"ML Analysis - {job_posting.title}",
                summary=ml_result['explanation']['summary'],
                detailed_analysis=ml_result,
                recommendations=[ml_result['explanation']['recommendation']],
                total_jobs_analyzed=1,
                fraudulent_count=1 if ml_result['is_fraudulent'] else 0,
                legitimate_count=0 if ml_result['is_fraudulent'] else 1,
                user=request.user
            )
            
            # Log the analysis
            SystemLog.objects.create(
                level='INFO',
                category='ML_ANALYSIS',
                message=f"ML analysis completed for job '{job_posting.title}'",
                metadata={
                    'job_id': job_posting.id,
                    'prediction': ml_result['prediction_label'],
                    'confidence': ml_result['confidence_score'],
                    'processing_time': ml_result['processing_time']
                },
                user=request.user
            )
            
            # Success message based on prediction
            if ml_result['is_fraudulent']:
                if ml_result['risk_level'] == 'high':
                    messages.error(
                        request, 
                        f'🚨 HIGH FRAUD RISK detected! Confidence: {ml_result["confidence_score"]:.1%}. '
                        f'Multiple red flags identified. Strongly recommend avoiding this job posting.'
                    )
                else:
                    messages.warning(
                        request, 
                        f'⚠️ Potential fraud detected with {ml_result["confidence_score"]:.1%} confidence. '
                        f'Please review the risk factors and proceed with caution.'
                    )
            else:
                messages.success(
                    request, 
                    f'✅ Job posting appears legitimate! Confidence: {ml_result["confidence_score"]:.1%}. '
                    f'ML models found no significant fraud indicators.'
                )
            
        except Exception as e:
            logger.error(f"Error in ML analysis for job {job_id}: {str(e)}")
            messages.error(request, f'Error during ML analysis: {str(e)}. Please try again.')
    
    return redirect('ml_models:job_posting_detail', job_id=job_id)

@login_required
def train_models(request):
    """
    Train ML models with latest data
    """
    if request.method == 'POST':
        try:
            trainer = JobFraudMLTrainer()
            
            # Check if we have sufficient data
            dataset_manager = JobFraudDatasetManager()
            df = dataset_manager.collect_training_data()
            
            if len(df) < 10:
                messages.warning(
                    request, 
                    f'Insufficient training data ({len(df)} samples). Need at least 10 labeled examples to train models effectively.'
                )
                return redirect('ml_models:ml_dashboard')
            
            # Train models
            results = trainer.train_all_models()
            
            # Generate performance report
            report = trainer.generate_model_report()
            
            # Create training report
            AnalysisReport.objects.create(
                report_type='training',
                title=f"Model Training Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                summary=f"Trained {len(results)} ML models with {len(df)} samples",
                detailed_analysis=results,
                recommendations=[report],
                total_jobs_analyzed=len(df),
                user=request.user
            )
            
            # Log training
            SystemLog.objects.create(
                level='INFO',
                category='MODEL_TRAINING',
                message=f"ML models trained successfully with {len(df)} samples",
                metadata={
                    'models_trained': list(results.keys()),
                    'training_samples': len(df),
                    'results': results
                },
                user=request.user
            )
            
            messages.success(
                request, 
                f'✅ Successfully trained {len(results)} ML models with {len(df)} samples. '
                f'Best performing model: {max(results.keys(), key=lambda k: results[k]["f1"])} '
                f'(F1 Score: {max(results.values(), key=lambda v: v["f1"])["f1"]:.3f})'
            )
            
        except Exception as e:
            logger.error(f"Error training models: {str(e)}")
            messages.error(request, f'Error during model training: {str(e)}')
    
    return redirect('ml_models:ml_dashboard')

@csrf_exempt
@require_http_methods(["POST"])
def api_ml_predict(request):
    """
    API endpoint for ML-based fraud prediction
    """
    try:
        data = json.loads(request.body)
        
        # Validate required fields
        required_fields = ['title', 'description', 'company_name']
        missing_fields = [field for field in required_fields if not data.get(field)]
        
        if missing_fields:
            return JsonResponse({
                'error': f'Missing required fields: {", ".join(missing_fields)}',
                'required_fields': required_fields
            }, status=400)
        
        # Get ML prediction
        predictor = get_predictor()
        ml_result = predictor.predict_fraud(data)
        
        # Format response
        response = {
            'status': 'success',
            'prediction': {
                'is_fraudulent': ml_result['is_fraudulent'],
                'fraud_probability': ml_result['fraud_probability'],
                'confidence_score': ml_result['confidence_score'],
                'prediction_label': ml_result['prediction_label'],
                'risk_level': ml_result['risk_level']
            },
            'explanation': ml_result['explanation'],
            'model_info': {
                'models_used': list(ml_result['model_predictions'].keys()),
                'ensemble_method': 'weighted_average',
                'processing_time': ml_result['processing_time']
            },
            'timestamp': ml_result['timestamp']
        }
        
        # Log API usage
        SystemLog.objects.create(
            level='INFO',
            category='API_PREDICTION',
            message=f"API prediction request processed",
            metadata={
                'prediction': ml_result['prediction_label'],
                'confidence': ml_result['confidence_score'],
                'processing_time': ml_result['processing_time'],
                'user_agent': request.META.get('HTTP_USER_AGENT', 'Unknown')
            }
        )
        
        return JsonResponse(response)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON data'}, status=400)
    except Exception as e:
        logger.error(f"API prediction error: {str(e)}")
        return JsonResponse({'error': f'Prediction failed: {str(e)}'}, status=500)

@login_required
def batch_analysis_ml(request):
    """
    Perform ML-based batch analysis on multiple job postings
    """
    if request.method == 'POST':
        try:
            posting_ids = request.POST.getlist('job_postings')
            
            if not posting_ids:
                messages.error(request, 'No job postings selected for analysis.')
                return redirect('ml_models:job_posting_list')
            
            # Create batch analysis record
            batch = BatchAnalysis.objects.create(
                name=f"ML Batch Analysis {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                total_jobs=len(posting_ids),
                created_by=request.user
            )
            
            predictor = get_predictor()
            analyzed_count = 0
            fraudulent_count = 0
            suspicious_count = 0
            legitimate_count = 0
            total_processing_time = 0
            
            # Get or create ML model for batch analysis
            best_model = MLModel.objects.filter(is_active=True).order_by('-f1_score').first()
            
            for posting_id in posting_ids:
                try:
                    job_posting = JobPosting.objects.get(id=posting_id)
                    
                    # Prepare job data
                    job_data = {
                        'title': job_posting.title,
                        'description': job_posting.description,
                        'company_name': job_posting.company_name,
                        'location': job_posting.location,
                        'salary_min': job_posting.salary_min,
                        'salary_max': job_posting.salary_max,
                        'requirements': job_posting.requirements,
                        'benefits': job_posting.benefits,
                        'employment_type': job_posting.employment_type,
                        'experience_level': job_posting.experience_level,
                        'contact_email': job_posting.contact_email,
                        'contact_phone': job_posting.contact_phone,
                        'remote_work': job_posting.remote_work,
                        'posted_date': job_posting.posted_date,
                        'deadline': job_posting.deadline,
                    }
                    
                    # Run ML analysis
                    ml_result = predictor.predict_fraud(job_data)
                    
                    # Create or update prediction
                    prediction, created = FraudPrediction.objects.get_or_create(
                        job_posting=job_posting,
                        defaults={
                            'ml_model': best_model,
                            'prediction': ml_result['prediction_label'],
                            'confidence_score': ml_result['confidence_score'],
                            'model_predictions': ml_result['model_predictions'],
                            'feature_scores': ml_result.get('feature_scores', {}),
                            'fraud_indicators': ml_result['explanation']['risk_factors'],
                            'processing_time': ml_result['processing_time']
                        }
                    )
                    
                    if not created:
                        prediction.prediction = ml_result['prediction_label']
                        prediction.confidence_score = ml_result['confidence_score']
                        prediction.fraud_indicators = ml_result['explanation']['risk_factors']
                        prediction.processing_time = ml_result['processing_time']
                        prediction.save()
                    
                    # Mark job as analyzed
                    job_posting.is_analyzed = True
                    job_posting.save()
                    
                    # Count results
                    analyzed_count += 1
                    total_processing_time += ml_result['processing_time']
                    
                    if ml_result['prediction_label'] == 'fraudulent':
                        fraudulent_count += 1
                    elif ml_result['prediction_label'] == 'suspicious':
                        suspicious_count += 1
                    else:
                        legitimate_count += 1
                        
                except JobPosting.DoesNotExist:
                    continue
                except Exception as job_error:
                    logger.error(f"Error analyzing job {posting_id} in ML batch: {str(job_error)}")
                    continue
            
            # Update batch analysis results
            batch.analyzed_jobs = analyzed_count
            batch.fraudulent_jobs = fraudulent_count
            batch.legitimate_jobs = legitimate_count
            batch.completed_at = datetime.now()
            batch.metadata = {
                'suspicious_jobs': suspicious_count,
                'average_processing_time': total_processing_time / max(analyzed_count, 1),
                'analysis_version': 'ML_2.0',
                'ml_models_used': list(predictor.loaded_models.keys())
            }
            batch.save()
            
            # Log batch analysis
            SystemLog.objects.create(
                level='INFO',
                category='ML_BATCH_ANALYSIS',
                message=f"ML batch analysis completed - {analyzed_count} jobs analyzed",
                metadata={
                    'batch_id': batch.id,
                    'fraudulent_count': fraudulent_count,
                    'suspicious_count': suspicious_count,
                    'processing_time': total_processing_time
                },
                user=request.user
            )
            
            # Success message with detailed results
            if fraudulent_count > 0 or suspicious_count > 0:
                messages.warning(
                    request, 
                    f'⚠️ ML batch analysis completed: {analyzed_count} jobs analyzed. '
                    f'Found {fraudulent_count} fraudulent and {suspicious_count} suspicious postings. '
                    f'Review flagged items carefully.'
                )
            else:
                messages.success(
                    request,
                    f'✅ ML batch analysis completed: {analyzed_count} jobs analyzed. '
                    f'All postings appear legitimate with no fraud indicators detected.'
                )
            
        except Exception as e:
            logger.error(f"Error in ML batch analysis: {str(e)}")
            messages.error(request, f'Error occurred during ML batch analysis: {str(e)}. Please try again.')
    
    return redirect('ml_models:job_posting_list')

@login_required
def model_performance(request):
    """
    Display model performance metrics and comparisons
    """
    try:
        # Get all active models
        active_models = MLModel.objects.filter(is_active=True).order_by('-f1_score')
        
        # Get predictor info
        predictor = get_predictor()
        model_info = predictor.get_model_info()
        
        # Calculate aggregate statistics
        total_predictions = FraudPrediction.objects.count()
        recent_predictions = FraudPrediction.objects.filter(
            created_at__gte=datetime.now() - timedelta(days=7)
        ).count()
        
        context = {
            'active_models': active_models,
            'model_info': model_info,
            'total_predictions': total_predictions,
            'recent_predictions': recent_predictions,
            'has_models': active_models.exists()
        }
        
        return render(request, 'ml_models/model_performance.html', context)
        
    except Exception as e:
        logger.error(f"Error loading model performance: {str(e)}")
        messages.error(request, f'Error loading model performance data: {str(e)}')
        return render(request, 'ml_models/model_performance.html', {'error': str(e)})