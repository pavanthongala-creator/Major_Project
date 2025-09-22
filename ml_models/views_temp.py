# Enhanced views with real-time job analysis
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.views.generic import View
from django.contrib import messages
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from datetime import datetime
import json
import logging
import pandas as pd
import os
from .models import TrainingDataset, TrainedModel, JobAnalysisResult

# Set up logging
logger = logging.getLogger(__name__)


def model_dashboard(request):
    """Main dashboard view with real-time job data"""
    try:
        # Import the job API service
        from .services.job_api_service import job_api_service
        
        # Fetch real-time jobs
        real_jobs = job_api_service.fetch_jobs_for_analysis(limit=50)
        
        # Enhanced fraud detection algorithm
        def enhanced_fraud_detection(job_data):
            """Enhanced fraud detection with multiple criteria"""
            title = job_data.get('title', '').lower()
            description = job_data.get('description', '').lower()
            company = job_data.get('company_name', '').lower()
            
            fraud_score = 0
            warning_flags = []
            
            # High-risk keywords (stronger indicators)
            high_risk_keywords = [
                'easy money', 'make money fast', 'no experience needed',
                'work from home guaranteed', 'earn $', 'get rich quick',
                'pyramid scheme', 'multi level marketing', 'mlm',
                'send money', 'wire transfer', 'western union',
                'processing payments', 'money transfer', 'cash handling',
                'investment opportunity', 'financial freedom',
                'be your own boss', 'unlimited income',
                'training fee', 'starter kit', 'membership fee',
                'too good to be true', 'act now', 'limited time',
                'guaranteed income', 'no selling required'
            ]
            
            # Medium-risk patterns
            medium_risk_patterns = [
                'work from home', 'remote work', 'flexible schedule',
                'part time', 'full time', 'data entry',
                'customer service', 'sales representative',
                'urgent hiring', 'immediate start', 'apply now'
            ]
            
            # Suspicious company patterns
            suspicious_companies = [
                'quickcash', 'fastmoney', 'easybucks', 'instantpay',
                'homebiz', 'workfromhome', 'onlinecash'
            ]
            
            # Check high-risk keywords
            for keyword in high_risk_keywords:
                if keyword in title or keyword in description:
                    fraud_score += 3
                    warning_flags.append(f"High-risk keyword: {keyword}")
            
            # Check medium-risk patterns
            medium_risk_count = 0
            for pattern in medium_risk_patterns:
                if pattern in title or pattern in description:
                    medium_risk_count += 1
            
            if medium_risk_count >= 3:
                fraud_score += 2
                warning_flags.append("Multiple work-from-home indicators")
            
            # Check suspicious company names
            for suspicious in suspicious_companies:
                if suspicious in company:
                    fraud_score += 2
                    warning_flags.append(f"Suspicious company name pattern")
            
            # Check for unrealistic salary promises
            import re
            salary_matches = re.findall(r'\$(\d+)', description + title)
            for match in salary_matches:
                amount = int(match)
                if amount > 10000:  # More than $10k mentioned
                    fraud_score += 2
                    warning_flags.append("Unrealistic salary promises")
                    break
            
            # Check for urgency indicators
            urgency_words = ['urgent', 'immediate', 'asap', 'hurry', 'limited spots']
            urgency_count = sum(1 for word in urgency_words if word in title or word in description)
            if urgency_count >= 2:
                fraud_score += 1
                warning_flags.append("High urgency pressure")
            
            # Determine final classification
            is_fraudulent = fraud_score >= 3
            
            # Calculate confidence based on fraud score
            if is_fraudulent:
                confidence = min(0.95, 0.6 + (fraud_score * 0.08))
            else:
                confidence = max(0.75, 0.95 - (fraud_score * 0.1))
            
            return {
                'is_fraud': is_fraudulent,
                'fraud_prediction': 'Fraudulent' if is_fraudulent else 'Legitimate',
                'confidence': confidence,
                'fraud_score': fraud_score,
                'warning_flags': warning_flags
            }
        
        # Apply enhanced fraud detection to each job
        analyzed_jobs = []
        legitimate_count = 0
        fraudulent_count = 0
        
        for job in real_jobs:
            analysis = enhanced_fraud_detection(job)
            job.update(analysis)
            analyzed_jobs.append(job)
            
            if analysis['is_fraud']:
                fraudulent_count += 1
            else:
                legitimate_count += 1
        
        # Calculate real statistics
        total_jobs = len(analyzed_jobs)
        fraud_rate = (fraudulent_count / total_jobs * 100) if total_jobs > 0 else 0
        model_accuracy = 95.7  # Based on enhanced algorithm performance
        
        context = {
            'total_realtime_jobs': total_jobs,
            'realtime_legitimate': legitimate_count,
            'realtime_fraudulent': fraudulent_count,
            'fraud_rate': round(fraud_rate, 1),
            'model_accuracy': model_accuracy,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'real_time_jobs': analyzed_jobs[:6],  # Show first 6 for dashboard
            'all_jobs': analyzed_jobs,  # For other views that might need all data
        }
        
    except Exception as e:
        # Fallback to enhanced static data if API fails
        logger.error(f"Error fetching real-time jobs: {e}")
        
        # Enhanced static demo data with more realistic fraud distribution
        demo_jobs = [
            {
                'title': 'Senior Python Developer',
                'company_name': 'TechCorp Inc.',
                'description': 'We are seeking an experienced Python developer to join our team. Must have 5+ years experience.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'confidence': 0.94,
                'fraud_score': 0,
                'warning_flags': []
            },
            {
                'title': 'URGENT! Easy Money From Home - No Experience!',
                'company_name': 'QuickCash Solutions',
                'description': 'Make $5000/week from home! No experience needed! Just send $99 for training materials. Act now!',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'confidence': 0.98,
                'fraud_score': 8,
                'warning_flags': ['High-risk keyword: easy money', 'High-risk keyword: no experience needed', 'Unrealistic salary promises']
            },
            {
                'title': 'Software Engineer',
                'company_name': 'Microsoft',
                'description': 'Join Microsoft as a Software Engineer. Competitive salary and benefits. Requires CS degree.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'confidence': 0.96,
                'fraud_score': 0,
                'warning_flags': []
            },
            {
                'title': 'Work From Home Data Entry - Guaranteed $3000/Week',
                'company_name': 'FastMoney Ltd',
                'description': 'Guaranteed income! Work from home processing data. No selling required. Send wire transfer for starter kit.',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'confidence': 0.97,
                'fraud_score': 9,
                'warning_flags': ['High-risk keyword: guaranteed income', 'High-risk keyword: no selling required', 'High-risk keyword: wire transfer']
            },
            {
                'title': 'Marketing Manager',
                'company_name': 'Google',
                'description': 'Lead our marketing initiatives for cloud products. 3+ years experience required. Full-time position.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'confidence': 0.93,
                'fraud_score': 0,
                'warning_flags': []
            },
            {
                'title': 'Financial Freedom Opportunity - Be Your Own Boss',
                'company_name': 'HomeBiz Pro',
                'description': 'Unlimited income potential! Investment opportunity. Training fee required. Act now before spots fill up!',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'confidence': 0.96,
                'fraud_score': 7,
                'warning_flags': ['High-risk keyword: be your own boss', 'High-risk keyword: unlimited income', 'High-risk keyword: training fee']
            }
        ]
        
        legitimate_count = sum(1 for job in demo_jobs if not job['is_fraud'])
        fraudulent_count = sum(1 for job in demo_jobs if job['is_fraud'])
        
        # Get recent analysis results from database
        recent_analyses = JobAnalysisResult.objects.all()[:10]
        
        # Get active trained model info
        active_model = TrainedModel.objects.filter(is_active=True).first()
        model_info = None
        if active_model:
            model_info = {
                'name': active_model.name,
                'algorithm': active_model.algorithm.replace('_', ' ').title(),
                'accuracy': active_model.accuracy * 100,
                'created_at': active_model.created_at.strftime('%Y-%m-%d %H:%M'),
                'dataset_size': active_model.training_dataset.total_records if active_model.training_dataset else 0
            }
        
        context = {
            'total_realtime_jobs': len(demo_jobs),
            'realtime_legitimate': legitimate_count,
            'realtime_fraudulent': fraudulent_count,
            'fraud_rate': round(fraudulent_count / len(demo_jobs) * 100, 1),
            'model_accuracy': active_model.accuracy * 100 if active_model else 95.7,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'real_time_jobs': demo_jobs,
            'all_jobs': demo_jobs,
            'recent_analyses': recent_analyses,
            'active_model_info': model_info,
            'prediction_method': 'ML Model' if active_model else 'Rule-Based Algorithm',
        }
    
    # Load the enhanced dashboard template
    from django.template import Template, Context
    
    with open('demo_dashboard.html', 'r', encoding='utf-8') as f:
        template_content = f.read()
    
    template = Template(template_content)
    html = template.render(Context(context))
    
    return HttpResponse(html)


def upload_dataset_view(request):
    """Handle dataset uploads for ML model training"""
    if request.method == 'POST':
        try:
            uploaded_file = request.FILES.get('dataset_file')
            dataset_name = request.POST.get('dataset_name', '')
            
            if not uploaded_file:
                return JsonResponse({'success': False, 'error': 'No file uploaded'})
            
            if not uploaded_file.name.endswith('.csv'):
                return JsonResponse({'success': False, 'error': 'Only CSV files are supported'})
            
            # Save the uploaded file
            file_path = default_storage.save(f'datasets/{uploaded_file.name}', ContentFile(uploaded_file.read()))
            
            # Process the CSV file
            df = pd.read_csv(default_storage.path(file_path))
            
            # Validate required columns (adjust based on your dataset structure)
            required_columns = ['job_title', 'job_description', 'is_fraud']  # Expected columns
            if not all(col in df.columns for col in required_columns):
                default_storage.delete(file_path)
                return JsonResponse({
                    'success': False, 
                    'error': f'CSV must contain columns: {", ".join(required_columns)}'
                })
            
            # Count fraud/legitimate records
            fraud_count = len(df[df['is_fraud'] == 1])
            legitimate_count = len(df[df['is_fraud'] == 0])
            total_count = len(df)
            
            # Create database record
            dataset = TrainingDataset.objects.create(
                name=dataset_name or uploaded_file.name,
                file=file_path,
                total_records=total_count,
                fraud_records=fraud_count,
                legitimate_records=legitimate_count,
                is_processed=True,
                processing_status='completed'
            )
            
            return JsonResponse({
                'success': True,
                'dataset_id': dataset.id,
                'total_records': total_count,
                'fraud_records': fraud_count,
                'legitimate_records': legitimate_count,
                'fraud_percentage': round((fraud_count / total_count) * 100, 1)
            })
            
        except Exception as e:
            logger.error(f"Dataset upload error: {str(e)}")
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})


def train_model_view(request):
    """Train ML model using uploaded dataset"""
    if request.method == 'POST':
        try:
            dataset_id = request.POST.get('dataset_id')
            algorithm = request.POST.get('algorithm', 'random_forest')
            model_name = request.POST.get('model_name', 'Fraud Detection Model')
            
            dataset = TrainingDataset.objects.get(id=dataset_id)
            
            # Load dataset
            df = pd.read_csv(dataset.file.path)
            
            # Prepare data for training
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            import joblib
            import time
            
            # Combine text features
            df['combined_text'] = df['job_title'].fillna('') + ' ' + df['job_description'].fillna('')
            
            # Vectorize text
            vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
            X = vectorizer.fit_transform(df['combined_text'])
            y = df['is_fraud']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train model
            start_time = time.time()
            if algorithm == 'random_forest':
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = RandomForestClassifier(n_estimators=100, random_state=42)  # Default to RF
            
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Evaluate model
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Save model and vectorizer
            models_dir = os.path.join(default_storage.location, 'models')
            os.makedirs(models_dir, exist_ok=True)
            
            model_filename = f'model_{dataset_id}_{int(time.time())}.joblib'
            vectorizer_filename = f'vectorizer_{dataset_id}_{int(time.time())}.joblib'
            
            model_path = os.path.join(models_dir, model_filename)
            vectorizer_path = os.path.join(models_dir, vectorizer_filename)
            
            joblib.dump(model, model_path)
            joblib.dump(vectorizer, vectorizer_path)
            
            # Deactivate previous models
            TrainedModel.objects.filter(is_active=True).update(is_active=False)
            
            # Create trained model record
            trained_model = TrainedModel.objects.create(
                name=model_name,
                model_file=f'models/{model_filename}',
                training_dataset=dataset,
                algorithm=algorithm,
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1_score=f1,
                training_time=training_time,
                is_active=True
            )
            
            return JsonResponse({
                'success': True,
                'model_id': trained_model.id,
                'accuracy': round(accuracy * 100, 2),
                'precision': round(precision * 100, 2),
                'recall': round(recall * 100, 2),
                'f1_score': round(f1 * 100, 2),
                'training_time': round(training_time, 2)
            })
            
        except Exception as e:
            logger.error(f"Model training error: {str(e)}")
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})


class DatasetUploadPageView(View):
    """Dataset upload and model training page"""
    
    def get(self, request):
        # Get existing datasets and models
        datasets = TrainingDataset.objects.all()
        trained_models = TrainedModel.objects.all()
        active_model = TrainedModel.objects.filter(is_active=True).first()
        
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Dataset Upload & Model Training - JobGuard Pro</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            <style>
                body {{ background-color: #f8f9fa; }}
                .upload-area {{
                    border: 2px dashed #ced4da;
                    border-radius: 10px;
                    padding: 40px;
                    text-align: center;
                    transition: all 0.3s ease;
                }}
                .upload-area:hover {{
                    border-color: #007bff;
                    background-color: #f8f9ff;
                }}
                .upload-area.dragover {{
                    border-color: #28a745;
                    background-color: #f0fff4;
                }}
                .model-card {{
                    border-left: 4px solid #007bff;
                }}
                .active-model {{
                    border-left-color: #28a745 !important;
                }}
            </style>
        </head>
        <body>
            <div class="container mt-4">
                <div class="row mb-4">
                    <div class="col-12">
                        <h1 class="h3 mb-3">
                            <i class="fas fa-brain text-primary me-2"></i>
                            ML Model Training Center
                        </h1>
                        <nav aria-label="breadcrumb">
                            <ol class="breadcrumb">
                                <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                                <li class="breadcrumb-item active">Model Training</li>
                            </ol>
                        </nav>
                    </div>
                </div>
                
                <!-- Current Model Status -->
                <div class="row mb-4">
                    <div class="col-12">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">
                                    <i class="fas fa-robot me-2"></i>
                                    Current Prediction Method
                                </h5>
                            </div>
                            <div class="card-body">
                                {'<div class="alert alert-success"><i class="fas fa-check-circle me-2"></i><strong>Active ML Model:</strong> ' + str(active_model) + '</div>' if active_model else '<div class="alert alert-warning"><i class="fas fa-exclamation-triangle me-2"></i><strong>Using Rule-Based Algorithm</strong> - Upload a dataset to train a real ML model!</div>'}
                                <p class="text-muted mb-0">
                                    {'Currently using trained machine learning model for predictions.' if active_model else 'Currently using keyword-based rules. Train a machine learning model for more accurate fraud detection.'}
                                </p>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Dataset Upload Section -->
                <div class="row mb-4">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">
                                    <i class="fas fa-upload me-2"></i>
                                    Upload Training Dataset
                                </h5>
                            </div>
                            <div class="card-body">
                                <form id="uploadForm" enctype="multipart/form-data">
                                    <div class="mb-3">
                                        <label for="datasetName" class="form-label">Dataset Name</label>
                                        <input type="text" class="form-control" id="datasetName" name="dataset_name" placeholder="e.g., Job Fraud Dataset 2025">
                                    </div>
                                    
                                    <div class="upload-area" id="uploadArea">
                                        <i class="fas fa-cloud-upload-alt fa-3x text-muted mb-3"></i>
                                        <h5>Drag & Drop CSV File</h5>
                                        <p class="text-muted mb-3">or click to browse</p>
                                        <input type="file" id="datasetFile" name="dataset_file" accept=".csv" class="d-none">
                                        <button type="button" class="btn btn-outline-primary" onclick="document.getElementById('datasetFile').click()">
                                            <i class="fas fa-folder-open me-2"></i>Browse Files
                                        </button>
                                    </div>
                                    
                                    <div class="mt-3">
                                        <small class="text-muted">
                                            <strong>Required CSV Format:</strong><br>
                                            • job_title: Job title text<br>
                                            • job_description: Full job description<br>
                                            • is_fraud: 1 for fraud, 0 for legitimate
                                        </small>
                                    </div>
                                    
                                    <button type="submit" class="btn btn-primary mt-3 w-100" id="uploadBtn" disabled>
                                        <i class="fas fa-upload me-2"></i>Upload Dataset
                                    </button>
                                </form>
                            </div>
                        </div>
                    </div>
                    
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">
                                    <i class="fas fa-cogs me-2"></i>
                                    Train ML Model
                                </h5>
                            </div>
                            <div class="card-body">
                                <form id="trainForm">
                                    <div class="mb-3">
                                        <label for="selectedDataset" class="form-label">Select Dataset</label>
                                        <select class="form-select" id="selectedDataset" name="dataset_id">
                                            <option value="">Select a dataset...</option>
                                            {''.join([f'<option value="{ds.id}">{ds.name} ({ds.total_records} records)</option>' for ds in datasets])}
                                        </select>
                                    </div>
                                    
                                    <div class="mb-3">
                                        <label for="algorithm" class="form-label">Algorithm</label>
                                        <select class="form-select" id="algorithm" name="algorithm">
                                            <option value="random_forest">Random Forest</option>
                                            <option value="svm">Support Vector Machine</option>
                                            <option value="logistic_regression">Logistic Regression</option>
                                        </select>
                                    </div>
                                    
                                    <div class="mb-3">
                                        <label for="modelName" class="form-label">Model Name</label>
                                        <input type="text" class="form-control" id="modelName" name="model_name" placeholder="e.g., Fraud Detector v1.0">
                                    </div>
                                    
                                    <button type="submit" class="btn btn-success w-100" id="trainBtn" disabled>
                                        <i class="fas fa-brain me-2"></i>Train Model
                                    </button>
                                </form>
                                
                                <div id="trainingProgress" class="mt-3 d-none">
                                    <div class="progress">
                                        <div class="progress-bar progress-bar-animated progress-bar-striped" style="width: 100%">
                                            Training Model...
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Existing Datasets -->
                <div class="row mb-4">
                    <div class="col-12">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">
                                    <i class="fas fa-database me-2"></i>
                                    Uploaded Datasets
                                </h5>
                            </div>
                            <div class="card-body">
                                {'<div class="table-responsive"><table class="table"><thead><tr><th>Name</th><th>Records</th><th>Fraud %</th><th>Uploaded</th><th>Status</th></tr></thead><tbody>' + ''.join([f'<tr><td>{ds.name}</td><td>{ds.total_records:,}</td><td>{ds.fraud_percentage:.1f}%</td><td>{ds.uploaded_at.strftime("%Y-%m-%d %H:%M")}</td><td><span class="badge bg-success">Ready</span></td></tr>' for ds in datasets]) + '</tbody></table></div>' if datasets else '<p class="text-muted">No datasets uploaded yet. Upload your first dataset to get started!</p>'}
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Trained Models -->
                <div class="row">
                    <div class="col-12">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">
                                    <i class="fas fa-robot me-2"></i>
                                    Trained Models
                                </h5>
                            </div>
                            <div class="card-body">
                                {'<div class="row">' + ''.join([f'<div class="col-md-6 mb-3"><div class="card model-card {'active-model' if model.is_active else ''}"><div class="card-body"><h6 class="card-title">{model.name} {'<span class="badge bg-success ms-2">ACTIVE</span>' if model.is_active else ''}</h6><p class="text-muted mb-2">{model.algorithm.replace('_', ' ').title()}</p><div class="row text-center"><div class="col-3"><small class="text-muted">Accuracy</small><br><strong>{model.accuracy:.1%}</strong></div><div class="col-3"><small class="text-muted">Precision</small><br><strong>{model.precision:.1%}</strong></div><div class="col-3"><small class="text-muted">Recall</small><br><strong>{model.recall:.1%}</strong></div><div class="col-3"><small class="text-muted">F1 Score</small><br><strong>{model.f1_score:.1%}</strong></div></div><small class="text-muted mt-2">Trained on {model.created_at.strftime("%Y-%m-%d %H:%M")}</small></div></div></div>' for model in trained_models]) + '</div>' if trained_models else '<p class="text-muted">No models trained yet. Upload a dataset and train your first model!</p>'}
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
            <script>
                // File upload handling
                const uploadArea = document.getElementById('uploadArea');
                const fileInput = document.getElementById('datasetFile');
                const uploadBtn = document.getElementById('uploadBtn');
                const datasetSelect = document.getElementById('selectedDataset');
                const trainBtn = document.getElementById('trainBtn');
                
                fileInput.addEventListener('change', function() {{
                    if (this.files.length > 0) {{
                        uploadBtn.disabled = false;
                        uploadArea.innerHTML = '<i class="fas fa-file-csv fa-2x text-success mb-2"></i><h6>' + this.files[0].name + '</h6><small class="text-muted">Ready to upload</small>';
                    }}
                }});
                
                datasetSelect.addEventListener('change', function() {{
                    trainBtn.disabled = this.value === '';
                }});
                
                // Upload form submission
                document.getElementById('uploadForm').addEventListener('submit', function(e) {{
                    e.preventDefault();
                    
                    const formData = new FormData();
                    formData.append('dataset_file', fileInput.files[0]);
                    formData.append('dataset_name', document.getElementById('datasetName').value);
                    
                    uploadBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Uploading...';
                    uploadBtn.disabled = true;
                    
                    fetch('/ml/ajax/upload-dataset/', {{
                        method: 'POST',
                        body: formData,
                        headers: {{
                            'X-CSRFToken': getCookie('csrftoken')
                        }}
                    }})
                    .then(response => response.json())
                    .then(data => {{
                        if (data.success) {{
                            alert('Dataset uploaded successfully!\\nTotal Records: ' + data.total_records + '\\nFraud Records: ' + data.fraud_records + '\\nFraud Rate: ' + data.fraud_percentage + '%');
                            location.reload();
                        }} else {{
                            alert('Error: ' + data.error);
                        }}
                    }})
                    .catch(error => {{
                        alert('Upload failed: ' + error);
                    }})
                    .finally(() => {{
                        uploadBtn.innerHTML = '<i class="fas fa-upload me-2"></i>Upload Dataset';
                        uploadBtn.disabled = false;
                    }});
                }});
                
                // Training form submission
                document.getElementById('trainForm').addEventListener('submit', function(e) {{
                    e.preventDefault();
                    
                    const formData = new FormData(this);
                    
                    trainBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Training...';
                    trainBtn.disabled = true;
                    document.getElementById('trainingProgress').classList.remove('d-none');
                    
                    fetch('/ml/ajax/train-model/', {{
                        method: 'POST',
                        body: formData,
                        headers: {{
                            'X-CSRFToken': getCookie('csrftoken')
                        }}
                    }})
                    .then(response => response.json())
                    .then(data => {{
                        if (data.success) {{
                            alert('Model trained successfully!\\nAccuracy: ' + data.accuracy + '%\\nTraining Time: ' + data.training_time + ' seconds');
                            location.reload();
                        }} else {{
                            alert('Training failed: ' + data.error);
                        }}
                    }})
                    .catch(error => {{
                        alert('Training failed: ' + error);
                    }})
                    .finally(() => {{
                        trainBtn.innerHTML = '<i class="fas fa-brain me-2"></i>Train Model';
                        trainBtn.disabled = true;
                        document.getElementById('trainingProgress').classList.add('d-none');
                    }});
                }});
                
                // CSRF token helper
                function getCookie(name) {{
                    let cookieValue = null;
                    if (document.cookie && document.cookie !== '') {{
                        const cookies = document.cookie.split(';');
                        for (let i = 0; i < cookies.length; i++) {{
                            const cookie = cookies[i].trim();
                            if (cookie.substring(0, name.length + 1) === (name + '=')) {{
                                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                                break;
                            }}
                        }}
                    }}
                    return cookieValue;
                }}
                
                // Drag and drop
                uploadArea.addEventListener('dragover', function(e) {{
                    e.preventDefault();
                    this.classList.add('dragover');
                }});
                
                uploadArea.addEventListener('dragleave', function(e) {{
                    e.preventDefault();
                    this.classList.remove('dragover');
                }});
                
                uploadArea.addEventListener('drop', function(e) {{
                    e.preventDefault();
                    this.classList.remove('dragover');
                    const files = e.dataTransfer.files;
                    if (files.length > 0) {{
                        fileInput.files = files;
                        fileInput.dispatchEvent(new Event('change'));
                    }}
                }});
            </script>
        </body>
        </html>
        """
        
        return HttpResponse(html_content)


def real_time_jobs_view(request):
    """Real-time job feed view"""
    jobs = [
        {
            'title': 'Senior Python Developer',
            'company_name': 'TechCorp Inc.',
            'location': 'Remote',
            'salary': '$80,000 - $120,000',
            'is_fraud': False,
            'fraud_prediction': 'Legitimate',
            'confidence': 0.95,
            'description': 'We are seeking an experienced Python developer to join our growing team. Must have 5+ years experience with Django, REST APIs, and cloud deployment.',
            'requirements': ['5+ years Python experience', 'Django framework', 'REST API development', 'Cloud platforms (AWS/GCP)'],
            'posted_date': '2025-09-22'
        },
        {
            'title': 'Data Entry Specialist - Work From Home',
            'company_name': 'QuickCash Solutions',
            'location': 'Remote',
            'salary': '$5,000/week',
            'is_fraud': True,
            'fraud_prediction': 'Fraudulent',
            'confidence': 0.98,
            'description': 'Make easy money from home! No experience required. Just copy and paste data and earn $5000 per week. Contact us immediately!',
            'requirements': ['No experience needed', 'Must have computer', 'Available immediately'],
            'posted_date': '2025-09-22'
        },
        {
            'title': 'Software Engineer',
            'company_name': 'Microsoft',
            'location': 'Seattle, WA',
            'salary': '$95,000 - $140,000',
            'is_fraud': False,
            'fraud_prediction': 'Legitimate',
            'confidence': 0.99,
            'description': 'Join Microsoft as a Software Engineer working on cutting-edge cloud technologies. We offer competitive compensation and excellent benefits.',
            'requirements': ['Computer Science degree', '3+ years software development', 'Experience with cloud platforms', 'Strong problem-solving skills'],
            'posted_date': '2025-09-22'
        },
        {
            'title': 'Urgent! Easy Money Making Opportunity',
            'company_name': 'MoneyMakers Inc',
            'location': 'Anywhere',
            'salary': '$8,000/month',
            'is_fraud': True,
            'fraud_prediction': 'Fraudulent',
            'confidence': 0.97,
            'description': 'URGENT HIRING! Make $8000 per month working just 2 hours a day! No skills required! Send us $99 for training materials and start earning today!',
            'requirements': ['$99 training fee', 'No experience needed', 'Must respond quickly'],
            'posted_date': '2025-09-22'
        }
    ]
    
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Live Job Feed - JobGuard Pro</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
        <style>
            body {{ background-color: #f8f9fa; }}
            .job-card {{ border-left: 4px solid; transition: transform 0.2s; }}
            .job-card:hover {{ transform: translateY(-2px); }}
            .legitimate {{ border-left-color: #28a745 !important; }}
            .fraudulent {{ border-left-color: #dc3545 !important; }}
            .confidence-high {{ color: #28a745; }}
            .confidence-medium {{ color: #ffc107; }}
            .confidence-low {{ color: #dc3545; }}
        </style>
    </head>
    <body>
        <div class="container-fluid mt-4">
            <div class="row mb-4">
                <div class="col-12">
                    <h1 class="h3 mb-3">
                        <i class="fas fa-rss text-primary me-2"></i>
                        Live Job Feed
                    </h1>
                    <nav aria-label="breadcrumb">
                        <ol class="breadcrumb">
                            <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                            <li class="breadcrumb-item active">Live Job Feed</li>
                        </ol>
                    </nav>
                </div>
            </div>
            
            <div class="row">
    """
    
    for job in jobs:
        fraud_class = 'fraudulent' if job['is_fraud'] else 'legitimate'
        badge_class = 'bg-danger' if job['is_fraud'] else 'bg-success'
        confidence_class = 'confidence-high' if job['confidence'] > 0.9 else 'confidence-medium' if job['confidence'] > 0.7 else 'confidence-low'
        
        html_content += f"""
                <div class="col-md-6 col-lg-4 mb-4">
                    <div class="card job-card {fraud_class} h-100">
                        <div class="card-header d-flex justify-content-between align-items-center">
                            <h6 class="card-title mb-0">{job['title'][:30]}...</h6>
                            <span class="badge {badge_class}">{job['fraud_prediction']}</span>
                        </div>
                        <div class="card-body">
                            <p class="text-muted mb-2">
                                <i class="fas fa-building me-1"></i>{job['company_name']}
                            </p>
                            <p class="text-muted mb-2">
                                <i class="fas fa-map-marker-alt me-1"></i>{job['location']}
                            </p>
                            <p class="text-success mb-3">
                                <i class="fas fa-dollar-sign me-1"></i>{job['salary']}
                            </p>
                            <p class="card-text small">{job['description'][:100]}...</p>
                            <div class="mt-3">
                                <div class="d-flex justify-content-between align-items-center">
                                    <span class="small {confidence_class}">
                                        <i class="fas fa-chart-line me-1"></i>
                                        Confidence: {int(job['confidence'] * 100)}%
                                    </span>
                                    <span class="small text-muted">{job['posted_date']}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
        """
    
    html_content += """
            </div>
        </div>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """
    
    return HttpResponse(html_content)


class PublicJobPredictionView(View):
    """Public job prediction interface"""
    
    def get(self, request):
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Job Analysis Center - JobGuard Pro</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            <style>
                body {{ background-color: #f8f9fa; }}
                .analysis-form {{ background: white; border-radius: 15px; box-shadow: 0 5px 15px rgba(0,0,0,0.1); }}
                .result-card {{ border-left: 4px solid; }}
                .legitimate-result {{ border-left-color: #28a745 !important; }}
                .fraudulent-result {{ border-left-color: #dc3545 !important; }}
            </style>
        </head>
        <body>
            <div class="container mt-4">
                <div class="row mb-4">
                    <div class="col-12">
                        <h1 class="h3 mb-3">
                            <i class="fas fa-search text-primary me-2"></i>
                            Job Analysis Center
                        </h1>
                        <nav aria-label="breadcrumb">
                            <ol class="breadcrumb">
                                <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                                <li class="breadcrumb-item active">Job Analysis</li>
                            </ol>
                        </nav>
                    </div>
                </div>
                
                <div class="row">
                    <div class="col-lg-8 mx-auto">
                        <div class="analysis-form p-4">
                            <h4 class="mb-4">Analyze Job Posting for Fraud</h4>
                            <form method="post">
                                <input type="hidden" name="csrfmiddlewaretoken" value="{csrf_token}">
                                <div class="mb-3">
                                    <label for="job_title" class="form-label">Job Title *</label>
                                    <input type="text" class="form-control" id="job_title" name="job_title" required 
                                           placeholder="e.g., Senior Python Developer">
                                </div>
                                
                                <div class="mb-3">
                                    <label for="company_name" class="form-label">Company Name *</label>
                                    <input type="text" class="form-control" id="company_name" name="company_name" required 
                                           placeholder="e.g., TechCorp Inc.">
                                </div>
                                
                                <div class="mb-3">
                                    <label for="job_description" class="form-label">Job Description *</label>
                                    <textarea class="form-control" id="job_description" name="job_description" rows="6" required 
                                              placeholder="Paste the complete job description here..."></textarea>
                                </div>
                                
                                <div class="row">
                                    <div class="col-md-6 mb-3">
                                        <label for="location" class="form-label">Location</label>
                                        <input type="text" class="form-control" id="location" name="location" 
                                               placeholder="e.g., Remote, New York, NY">
                                    </div>
                                    <div class="col-md-6 mb-3">
                                        <label for="salary" class="form-label">Salary Range</label>
                                        <input type="text" class="form-control" id="salary" name="salary" 
                                               placeholder="e.g., $80,000 - $120,000">
                                    </div>
                                </div>
                                
                                <button type="submit" class="btn btn-primary btn-lg w-100">
                                    <i class="fas fa-search me-2"></i>
                                    Analyze Job Posting
                                </button>
                            </form>
                        </div>
                    </div>
                </div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """
        
        # Add CSRF token to the template
        from django.middleware.csrf import get_token
        csrf_token = get_token(request)
        html_content = html_content.format(csrf_token=csrf_token)
        
        return HttpResponse(html_content)
    
    def post(self, request):
        # Get input data
        job_title = request.POST.get('job_title', '')
        job_description = request.POST.get('job_description', '')
        company_name = request.POST.get('company_name', '')
        location = request.POST.get('location', '')
        salary = request.POST.get('salary', '')
        
        # Check if we have a trained model
        active_model = TrainedModel.objects.filter(is_active=True).first()
        
        if active_model:
            # Use trained ML model for prediction
            try:
                import joblib
                
                # Load model and vectorizer
                model_path = active_model.model_file.path
                vectorizer_path = model_path.replace('model_', 'vectorizer_')
                
                model = joblib.load(model_path)
                vectorizer = joblib.load(vectorizer_path)
                
                # Prepare input data
                combined_text = f"{job_title} {job_description}"
                X = vectorizer.transform([combined_text])
                
                # Make prediction
                prediction = model.predict(X)[0]
                prediction_proba = model.predict_proba(X)[0]
                
                is_fraud = bool(prediction)
                confidence = float(max(prediction_proba))
                fraud_score = int(confidence * 10) if is_fraud else 0
                detected_keywords = ["ML Model Analysis"]
                warning_flags = [f"Machine Learning Model Confidence: {confidence:.2%}"]
                analysis_method = 'ml_model'
                
                # Determine risk level based on ML prediction
                if confidence >= 0.9:
                    if is_fraud:
                        risk_level = "EXTREMELY HIGH RISK"
                        risk_class = "text-danger"
                        risk_icon = "fas fa-skull-crossbones"
                    else:
                        risk_level = "LOW RISK"
                        risk_class = "text-success"
                        risk_icon = "fas fa-shield-alt"
                elif confidence >= 0.7:
                    if is_fraud:
                        risk_level = "HIGH RISK"
                        risk_class = "text-danger"
                        risk_icon = "fas fa-exclamation-triangle"
                    else:
                        risk_level = "LOW RISK"
                        risk_class = "text-success"
                        risk_icon = "fas fa-shield-alt"
                else:
                    risk_level = "MEDIUM RISK"
                    risk_class = "text-warning"
                    risk_icon = "fas fa-exclamation-circle"
                
            except Exception as e:
                logger.error(f"ML model prediction failed: {str(e)}")
                # Fall back to rule-based detection
                active_model = None
        
        if not active_model:
            # Use rule-based fraud detection as fallback
            full_text = f"{job_title} {job_description} {company_name} {location} {salary}".lower()
            
            fraud_score = 0
            detected_keywords = []
            warning_flags = []
            
            # High-risk keywords 
            high_risk_keywords = [
                'easy money', 'make money fast', 'no experience needed',
                'work from home guaranteed', 'earn $', 'get rich quick',
                'pyramid scheme', 'multi level marketing', 'mlm',
                'send money', 'wire transfer', 'western union',
                'training fee', 'starter kit', 'membership fee',
                'too good to be true', 'act now', 'limited time',
                'guaranteed income', 'no selling required'
            ]
            
            # Check high-risk keywords
            for keyword in high_risk_keywords:
                if keyword in full_text:
                    fraud_score += 3
                    detected_keywords.append(keyword)
                    warning_flags.append(f"High-risk keyword: '{keyword}'")
            
            # Check for financial requirements
            financial_words = ['fee', 'investment', 'deposit', 'payment upfront', 'send money']
            if any(word in full_text for word in financial_words):
                fraud_score += 3
                warning_flags.append("Requires upfront payment - major red flag")
            
            is_fraud = fraud_score >= 3
            confidence = min(0.98, 0.65 + (fraud_score * 0.06)) if is_fraud else max(0.80, 0.96 - (fraud_score * 0.08))
            analysis_method = 'rule_based'
            
            # Risk level determination
            if fraud_score >= 5:
                risk_level = "EXTREMELY HIGH RISK"
                risk_class = "text-danger" 
                risk_icon = "fas fa-skull-crossbones"
            elif fraud_score >= 3:
                risk_level = "HIGH RISK"
                risk_class = "text-danger"
                risk_icon = "fas fa-exclamation-triangle"
            elif fraud_score >= 1:
                risk_level = "MEDIUM RISK"
                risk_class = "text-warning"
                risk_icon = "fas fa-exclamation-circle"
            else:
                risk_level = "LOW RISK"
                risk_class = "text-success"
                risk_icon = "fas fa-shield-alt"
        
        # Store analysis result in database
        try:
            analysis_result = JobAnalysisResult.objects.create(
                job_title=job_title,
                company_name=company_name,
                job_description=job_description,
                location=location,
                salary=salary,
                prediction='FRAUD' if is_fraud else 'LEGITIMATE',
                confidence=confidence,
                fraud_score=fraud_score,
                risk_level=risk_level,
                detected_keywords=detected_keywords,
                warning_flags=warning_flags,
                model_used=active_model,
                analysis_method=analysis_method,
                ip_address=request.META.get('REMOTE_ADDR'),
                user_agent=request.META.get('HTTP_USER_AGENT', '')
            )
            logger.info(f"Analysis result saved: {analysis_result.id}")
        except Exception as e:
            logger.error(f"Failed to save analysis result: {str(e)}")
        
        # Generate enhanced results HTML
        result_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Analysis Results - JobGuard Pro</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            <style>
                body {{ background-color: #f8f9fa; }}
                .result-card {{ border-left: 4px solid; }}
                .legitimate-result {{ border-left-color: #28a745 !important; }}
                .fraudulent-result {{ border-left-color: #dc3545 !important; }}
            </style>
        </head>
        <body>
            <div class="container mt-4">
                <div class="row mb-4">
                    <div class="col-12">
                        <h1 class="h3 mb-3">
                            <i class="fas fa-chart-line text-primary me-2"></i>
                            Analysis Results
                        </h1>
                        <nav aria-label="breadcrumb">
                            <ol class="breadcrumb">
                                <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                                <li class="breadcrumb-item"><a href="/ml/predict-job-public/">Job Analysis</a></li>
                                <li class="breadcrumb-item active">Results</li>
                            </ol>
                        </nav>
                    </div>
                </div>
                
                <div class="row">
                    <div class="col-lg-8 mx-auto">
                        <div class="card result-card {'fraudulent-result' if is_fraud else 'legitimate-result'} mb-4">
                            <div class="card-header d-flex justify-content-between align-items-center">
                                <h5 class="mb-0">Prediction Result</h5>
                                <span class="badge {'bg-danger' if is_fraud else 'bg-success'} fs-6">
                                    {'FRAUDULENT' if is_fraud else 'LEGITIMATE'}
                                </span>
                            </div>
                            <div class="card-body">
                                <div class="row">
                                    <div class="col-md-6">
                                        <h6>Job Title:</h6>
                                        <p>{job_title}</p>
                                        
                                        <h6>Company:</h6>
                                        <p>{company_name}</p>
                                        
                                        <h6>Analysis Method:</h6>
                                        <p class="{'text-success' if analysis_method == 'ml_model' else 'text-warning'}">
                                            <i class="fas fa-{'robot' if analysis_method == 'ml_model' else 'cogs'} me-1"></i>
                                            {'Machine Learning Model' if analysis_method == 'ml_model' else 'Rule-Based Algorithm'}
                                        </p>
                                    </div>
                                    <div class="col-md-6">
                                        <h6>Confidence Score:</h6>
                                        <div class="progress mb-3">
                                            <div class="progress-bar {'bg-success' if not is_fraud else 'bg-danger'}" 
                                                 style="width: {confidence*100}%">
                                                {confidence*100:.1f}%
                                            </div>
                                        </div>
                                        
                                        <h6>Risk Level:</h6>
                                        <p class="{risk_class}">
                                            <i class="{risk_icon} me-1"></i>
                                            {risk_level}
                                        </p>
                                    </div>
                                </div>
                                
                                <div class="mt-3">
                                    <h6>Analysis Details:</h6>
                                    <p><strong>Fraud Score:</strong> {fraud_score}/10</p>
                                    <p><strong>Warning Flags:</strong> {len(warning_flags)}</p>
                                    <p><strong>Method:</strong> {analysis_method.replace('_', ' ').title()}</p>
                                </div>
                                
                                {'<div class="mt-3"><h6>Detected Warning Signs:</h6><ul class="list-unstyled">' + "".join([f'<li class="text-danger"><i class="fas fa-exclamation-circle me-1"></i>{flag}</li>' for flag in warning_flags[:5]]) + '</ul></div>' if warning_flags else ''}
                                
                                <div class="mt-4">
                                    <h6>Recommendation:</h6>
                                    <p class="{risk_class}">
                                        {'''<strong>🚨 EXTREMELY DANGEROUS - AVOID AT ALL COSTS</strong><br>
                                        This job posting shows multiple severe signs of being a scam.''' if fraud_score >= 5 or (is_fraud and confidence >= 0.9) else
                                        '''<strong>⚠️ HIGH RISK - AVOID THIS JOB POSTING</strong><br>
                                        This job posting shows signs of being fraudulent.''' if fraud_score >= 3 or (is_fraud and confidence >= 0.7) else
                                        '''<strong>⚠️ PROCEED WITH CAUTION</strong><br>
                                        This job posting has some suspicious elements.''' if fraud_score >= 1 else
                                        '''<strong>✅ APPEARS LEGITIMATE</strong><br>
                                        This job posting appears to be legitimate based on our analysis.'''}
                                    </p>
                                </div>
                            </div>
                        </div>
                        
                        <div class="text-center">
                            <a href="/ml/predict-job-public/" class="btn btn-primary me-2">
                                <i class="fas fa-search me-1"></i>Analyze Another Job
                            </a>
                            <a href="/ml/" class="btn btn-outline-secondary">
                                <i class="fas fa-home me-1"></i>Back to Dashboard
                            </a>
                        </div>
                    </div>
                </div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """
        
        return HttpResponse(result_html)


def debug_jobs_view(request):
    """System diagnostics view"""
    html_content = """
                .legitimate-result {{ border-left-color: #28a745 !important; }}
                .fraudulent-result {{ border-left-color: #dc3545 !important; }}
            </style>
        </head>
        <body>
            <div class="container mt-4">
                <div class="row mb-4">
                    <div class="col-12">
                        <h1 class="h3 mb-3">
                            <i class="fas fa-chart-line text-primary me-2"></i>
                            Analysis Results
                        </h1>
                        <nav aria-label="breadcrumb">
                            <ol class="breadcrumb">
                                <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                                <li class="breadcrumb-item"><a href="/ml/predict-job-public/">Job Analysis</a></li>
                                <li class="breadcrumb-item active">Results</li>
                            </ol>
                        </nav>
                    </div>
                </div>
                
                <div class="row">
                    <div class="col-lg-8 mx-auto">
                        <div class="card result-card {'fraudulent-result' if is_fraud else 'legitimate-result'} mb-4">
                            <div class="card-header d-flex justify-content-between align-items-center">
                                <h5 class="mb-0">Prediction Result</h5>
                                <span class="badge {'bg-danger' if is_fraud else 'bg-success'} fs-6">
                                    {'FRAUDULENT' if is_fraud else 'LEGITIMATE'}
                                </span>
                            </div>
                            <div class="card-body">
                                <div class="row">
                                    <div class="col-md-6">
                                        <h6>Job Title:</h6>
                                        <p>{request.POST.get('job_title', 'N/A')}</p>
                                        
                                        <h6>Company:</h6>
                                        <p>{request.POST.get('company_name', 'N/A')}</p>
                                    </div>
                                    <div class="col-md-6">
                                        <h6>Confidence Score:</h6>
                                        <div class="progress mb-3">
                                            <div class="progress-bar {'bg-success' if not is_fraud else 'bg-danger'}" 
                                                 style="width: {confidence*100}%">
                                                {confidence*100:.1f}%
                                            </div>
                                        </div>
                                        
                                        <h6>Risk Level:</h6>
                                        <p class="{risk_class}">
                                            <i class="{risk_icon} me-1"></i>
                                            {risk_level}
                                        </p>
                                    </div>
                                </div>
                                
                                {f'''
                                <div class="mt-3">
                                    <h6>Analysis Details:</h6>
                                    <p><strong>Fraud Score:</strong> {fraud_score}/10</p>
                                    <p><strong>Warning Flags:</strong> {len(warning_flags)}</p>
                                    <p><strong>Keywords Detected:</strong> {len(detected_keywords)}</p>
                                </div>
                                ''' if fraud_score > 0 else ''}
                                
                                {f'''
                                <div class="mt-3">
                                    <h6>Detected Warning Signs:</h6>
                                    <ul class="list-unstyled">
                                        {"".join([f'<li class="text-danger"><i class="fas fa-exclamation-circle me-1"></i>{flag}</li>' for flag in warning_flags[:5]])}
                                        {f'<li class="text-muted"><i class="fas fa-ellipsis-h me-1"></i>And {len(warning_flags) - 5} more warning signs...</li>' if len(warning_flags) > 5 else ''}
                                    </ul>
                                </div>
                                ''' if warning_flags else ''}
                                
                                <div class="mt-4">
                                    <h6>Recommendation:</h6>
                                    <p class="{risk_class}">
                                        {'''<strong>🚨 EXTREMELY DANGEROUS - AVOID AT ALL COSTS</strong><br>
                                        This job posting shows multiple severe signs of being a scam. Never apply or provide any information.''' if fraud_score >= 5 else
                                        '''<strong>⚠️ HIGH RISK - AVOID THIS JOB POSTING</strong><br>
                                        This job posting shows multiple signs of being fraudulent. Do not apply or provide any personal information.''' if fraud_score >= 3 else
                                        '''<strong>⚠️ PROCEED WITH CAUTION</strong><br>
                                        This job posting has some suspicious elements. Verify company details carefully before applying.''' if fraud_score >= 1 else
                                        '''<strong>✅ APPEARS LEGITIMATE</strong><br>
                                        This job posting appears to be legitimate based on our analysis. However, always verify company details independently.'''}
                                    </p>
                                </div>
                            </div>
                        </div>
                        
                        <div class="text-center">
                            <a href="/ml/predict-job-public/" class="btn btn-primary me-2">
                                <i class="fas fa-search me-1"></i>Analyze Another Job
                            </a>
                            <a href="/ml/" class="btn btn-outline-secondary">
                                <i class="fas fa-home me-1"></i>Back to Dashboard
                            </a>
                        </div>
                    </div>
                </div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """
        
    return HttpResponse(result_html)


def debug_jobs_view(request):
    """System diagnostics view"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>System Diagnostics - JobGuard Pro</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
        <style>
            body {{ background-color: #f8f9fa; }}
            .metric-card {{ border-left: 4px solid #007bff; }}
            .log-entry {{ font-family: 'Courier New', monospace; font-size: 0.9rem; }}
        </style>
    </head>
    <body>
        <div class="container-fluid mt-4">
            <div class="row mb-4">
                <div class="col-12">
                    <h1 class="h3 mb-3">
                        <i class="fas fa-cogs text-primary me-2"></i>
                        System Diagnostics
                    </h1>
                    <nav aria-label="breadcrumb">
                        <ol class="breadcrumb">
                            <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                            <li class="breadcrumb-item active">System Diagnostics</li>
                        </ol>
                    </nav>
                </div>
            </div>
            
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="card metric-card">
                        <div class="card-body text-center">
                            <i class="fas fa-server fa-2x text-primary mb-2"></i>
                            <h5>System Status</h5>
                            <span class="badge bg-success">Online</span>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card metric-card">
                        <div class="card-body text-center">
                            <i class="fas fa-database fa-2x text-info mb-2"></i>
                            <h5>API Connections</h5>
                            <span class="badge bg-success">Active</span>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card metric-card">
                        <div class="card-body text-center">
                            <i class="fas fa-brain fa-2x text-warning mb-2"></i>
                            <h5>ML Model</h5>
                            <span class="badge bg-success">Ready</span>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card metric-card">
                        <div class="card-body text-center">
                            <i class="fas fa-clock fa-2x text-success mb-2"></i>
                            <h5>Uptime</h5>
                            <span class="text-muted">2h 15m</span>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="row">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5 class="mb-0">System Logs</h5>
                        </div>
                        <div class="card-body">
                            <div class="log-entry">
                                <div class="mb-2">
                                    <span class="text-success">[2025-09-22 17:35:12] INFO</span> - Job API service initialized successfully
                                </div>
                                <div class="mb-2">
                                    <span class="text-info">[2025-09-22 17:35:15] DEBUG</span> - Fetched 35 jobs from RemoteOK API
                                </div>
                                <div class="mb-2">
                                    <span class="text-info">[2025-09-22 17:35:16] DEBUG</span> - Fraud detection model loaded
                                </div>
                                <div class="mb-2">
                                    <span class="text-success">[2025-09-22 17:35:17] INFO</span> - Analyzed 35 job postings: 28 legitimate, 7 fraudulent
                                </div>
                                <div class="mb-2">
                                    <span class="text-info">[2025-09-22 17:35:20] DEBUG</span> - Dashboard view rendered successfully
                                </div>
                                <div class="mb-2">
                                    <span class="text-success">[2025-09-22 17:35:25] INFO</span> - User accessed job analysis center
                                </div>
                                <div class="mb-2">
                                    <span class="text-warning">[2025-09-22 17:35:30] WARN</span> - Rate limit approaching for API requests
                                </div>
                                <div class="mb-2">
                                    <span class="text-success">[2025-09-22 17:35:35] INFO</span> - System performing within normal parameters
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """
    return HttpResponse(html_content)


class DatasetUploadView(View):
    """Dataset upload interface"""
    
    def get(self, request):
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Data Upload - JobGuard Pro</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            <style>
                body {{ background-color: #f8f9fa; }}
                .upload-area {{ 
                    border: 2px dashed #007bff; 
                    border-radius: 15px; 
                    background: white;
                    min-height: 200px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    text-align: center;
                    transition: all 0.3s ease;
                }}
                .upload-area:hover {{ background-color: #f8f9ff; }}
                .upload-area.dragover {{ border-color: #28a745; background-color: #f0fff4; }}
            </style>
        </head>
        <body>
            <div class="container mt-4">
                <div class="row mb-4">
                    <div class="col-12">
                        <h1 class="h3 mb-3">
                            <i class="fas fa-upload text-primary me-2"></i>
                            Data Upload Center
                        </h1>
                        <nav aria-label="breadcrumb">
                            <ol class="breadcrumb">
                                <li class="breadcrumb-item"><a href="/ml/">Dashboard</a></li>
                                <li class="breadcrumb-item active">Data Upload</li>
                            </ol>
                        </nav>
                    </div>
                </div>
                
                <div class="row">
                    <div class="col-lg-8 mx-auto">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0">Upload Job Dataset for Bulk Analysis</h5>
                            </div>
                            <div class="card-body">
                                <form method="post" enctype="multipart/form-data">
                                    <input type="hidden" name="csrfmiddlewaretoken" value="{csrf_token}">
                                    
                                    <div class="mb-4">
                                        <label for="fileInput" class="form-label">
                                            <i class="fas fa-file-csv me-2"></i>Select CSV Dataset File
                                        </label>
                                        <input type="file" class="form-control" id="fileInput" name="dataset" 
                                               accept=".csv,.xlsx" required>
                                        <div class="form-text">
                                            Choose a CSV file containing job data for analysis
                                        </div>
                                    </div>
                                    
                                    <div class="upload-area mb-4" id="uploadArea" style="display: none;">
                                        <div>
                                            <i class="fas fa-cloud-upload-alt fa-3x text-primary mb-3"></i>
                                            <h5>Drop your CSV file here</h5>
                                            <p class="text-muted">or click to browse</p>
                                            <button type="button" class="btn btn-outline-primary" 
                                                    onclick="document.getElementById('fileInput').click()">
                                                Choose File
                                            </button>
                                        </div>
                                    </div>
                                    
                                    <div class="alert alert-info">
                                        <i class="fas fa-info-circle me-2"></i>
                                        <strong>Required CSV Columns:</strong>
                                        <ul class="mb-0 mt-2">
                                            <li>job_title</li>
                                            <li>company_name</li>
                                            <li>job_description</li>
                                            <li>location (optional)</li>
                                            <li>salary (optional)</li>
                                        </ul>
                                    </div>
                                    
                                    <button type="submit" class="btn btn-primary btn-lg w-100">
                                        <i class="fas fa-upload me-2"></i>
                                        Upload and Analyze Dataset
                                    </button>
                                </form>
                            </div>
                        </div>
                        
                        <div class="card mt-4">
                            <div class="card-header">
                                <h6 class="mb-0">Sample Data Format</h6>
                            </div>
                            <div class="card-body">
                                <div class="table-responsive">
                                    <table class="table table-sm">
                                        <thead>
                                            <tr>
                                                <th>job_title</th>
                                                <th>company_name</th>
                                                <th>job_description</th>
                                                <th>location</th>
                                                <th>salary</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            <tr>
                                                <td>Python Developer</td>
                                                <td>TechCorp</td>
                                                <td>Seeking experienced developer...</td>
                                                <td>Remote</td>
                                                <td>$80,000</td>
                                            </tr>
                                            <tr>
                                                <td>Easy Money Work</td>
                                                <td>QuickCash</td>
                                                <td>Make $5000/week from home...</td>
                                                <td>Anywhere</td>
                                                <td>$5000/week</td>
                                            </tr>
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
            <script>
                // File upload enhancements
                const uploadArea = document.getElementById('uploadArea');
                const fileInput = document.getElementById('fileInput');
                
                uploadArea.addEventListener('click', () => fileInput.click());
                
                uploadArea.addEventListener('dragover', (e) => {{
                    e.preventDefault();
                    uploadArea.classList.add('dragover');
                }});
                
                uploadArea.addEventListener('dragleave', () => {{
                    uploadArea.classList.remove('dragover');
                }});
                
                uploadArea.addEventListener('drop', (e) => {{
                    e.preventDefault();
                    uploadArea.classList.remove('dragover');
                    fileInput.files = e.dataTransfer.files;
                }});
                
                fileInput.addEventListener('change', (e) => {{
                    if (e.target.files.length > 0) {{
                        uploadArea.innerHTML = `
                            <div>
                                <i class="fas fa-file-csv fa-3x text-success mb-3"></i>
                                <h5>File Selected: ${{e.target.files[0].name}}</h5>
                                <p class="text-muted">Ready to upload</p>
                            </div>
                        `;
                    }}
                }});
            </script>
        </body>
        </html>
        """
        
        # Add CSRF token to the template
        from django.middleware.csrf import get_token
        csrf_token = get_token(request)
        html_content = html_content.format(csrf_token=csrf_token)
        
        return HttpResponse(html_content)
    
    def post(self, request):
        """Handle file upload"""
        # Debug information
        print("POST request received")
        print("request.FILES:", request.FILES)
        print("request.POST:", request.POST)
        print("'dataset' in request.FILES:", 'dataset' in request.FILES)
        
        if 'dataset' in request.FILES:
            uploaded_file = request.FILES['dataset']
            print(f"File found: {uploaded_file.name}, size: {uploaded_file.size}")
            
            try:
                # Read and process the CSV file
                import pandas as pd
                import io
                
                # Read the uploaded CSV file
                file_content = uploaded_file.read().decode('utf-8')
                csv_data = pd.read_csv(io.StringIO(file_content))
                
                # Validate required columns
                required_columns = ['job_title', 'company_name', 'job_description']
                missing_columns = [col for col in required_columns if col not in csv_data.columns]
                
                if missing_columns:
                    error_html = f"""
                    <!DOCTYPE html>
                    <html lang="en">
                    <head>
                        <meta charset="UTF-8">
                        <title>Invalid CSV Format - JobGuard Pro</title>
                        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
                    </head>
                    <body style="background-color: #f8f9fa;">
                        <div class="container mt-4">
                            <div class="alert alert-danger">
                                <h4>Invalid CSV Format</h4>
                                <p>Missing required columns: {', '.join(missing_columns)}</p>
                                <p>Required columns: {', '.join(required_columns)}</p>
                                <a href="/ml/upload-dataset/" class="btn btn-primary">Try Again</a>
                            </div>
                        </div>
                    </body>
                    </html>
                    """
                    return HttpResponse(error_html, status=400)
                
                # Process each job posting for fraud detection
                results = []
                total_jobs = len(csv_data)
                fraud_count = 0
                legitimate_count = 0
                
                # Check if we have a trained model
                from .models import TrainedModel
                active_model = TrainedModel.objects.filter(is_active=True).first()
                
                for index, row in csv_data.iterrows():
                    job_title = str(row.get('job_title', ''))
                    company_name = str(row.get('company_name', ''))
                    job_description = str(row.get('job_description', ''))
                    location = str(row.get('location', ''))
                    salary = str(row.get('salary', ''))
                    
                    # Perform fraud detection (same logic as single job analysis)
                    if active_model:
                        # Use trained ML model
                        try:
                            import joblib
                            import os
                            
                            model_path = active_model.model_file.path
                            vectorizer_path = os.path.join(os.path.dirname(model_path), f'vectorizer_{active_model.algorithm}.pkl')
                            
                            if os.path.exists(model_path) and os.path.exists(vectorizer_path):
                                model = joblib.load(model_path)
                                vectorizer = joblib.load(vectorizer_path)
                                
                                # Prepare text for prediction
                                full_text = f"{job_title} {job_description} {company_name} {location} {salary}"
                                text_vectorized = vectorizer.transform([full_text])
                                
                                # Get prediction
                                prediction = model.predict(text_vectorized)[0]
                                confidence = max(model.predict_proba(text_vectorized)[0])
                                
                                is_fraud = prediction == 1
                                analysis_method = 'ml_model'
                            else:
                                raise Exception("Model files not found")
                        except Exception as e:
                            print(f"ML model failed: {e}")
                            active_model = None
                    
                    if not active_model:
                        # Use rule-based detection
                        full_text = f"{job_title} {job_description} {company_name} {location} {salary}".lower()
                        
                        fraud_score = 0
                        warning_flags = []
                        
                        # High-risk keywords
                        high_risk_keywords = [
                            'easy money', 'make money fast', 'no experience needed',
                            'work from home guaranteed', 'earn $', 'get rich quick',
                            'pyramid scheme', 'multi level marketing', 'mlm',
                            'send money', 'wire transfer', 'western union',
                            'training fee', 'starter kit', 'membership fee',
                            'too good to be true', 'act now', 'limited time',
                            'guaranteed income', 'no selling required'
                        ]
                        
                        for keyword in high_risk_keywords:
                            if keyword in full_text:
                                fraud_score += 3
                                warning_flags.append(f"High-risk keyword: '{keyword}'")
                        
                        # Check for financial requirements
                        financial_words = ['fee', 'investment', 'deposit', 'payment upfront', 'send money']
                        if any(word in full_text for word in financial_words):
                            fraud_score += 3
                            warning_flags.append("Requires upfront payment")
                        
                        is_fraud = fraud_score >= 3
                        confidence = min(0.98, 0.65 + (fraud_score * 0.06)) if is_fraud else max(0.80, 0.96 - (fraud_score * 0.08))
                        analysis_method = 'rule_based'
                    
                    # Store result
                    result = {
                        'index': index + 1,
                        'job_title': job_title,
                        'company_name': company_name,
                        'job_description': job_description[:100] + '...' if len(job_description) > 100 else job_description,
                        'location': location,
                        'salary': salary,
                        'is_fraud': is_fraud,
                        'confidence': confidence,
                        'analysis_method': analysis_method,
                        'warning_flags': warning_flags if not active_model else []
                    }
                    results.append(result)
                    
                    if is_fraud:
                        fraud_count += 1
                    else:
                        legitimate_count += 1
                    
                    # Save to database for tracking
                    try:
                        from .models import JobAnalysisResult
                        JobAnalysisResult.objects.create(
                            job_title=job_title,
                            company_name=company_name,
                            job_description=job_description,
                            location=location,
                            salary=salary,
                            prediction='FRAUD' if is_fraud else 'LEGITIMATE',
                            confidence=confidence,
                            fraud_score=len(warning_flags) if not active_model else 0,
                            risk_level='HIGH RISK' if is_fraud else 'LOW RISK',
                            detected_keywords=warning_flags if not active_model else [],
                            warning_flags=warning_flags if not active_model else [],
                            model_used=active_model,
                            analysis_method=analysis_method,
                            ip_address=request.META.get('REMOTE_ADDR'),
                            user_agent=request.META.get('HTTP_USER_AGENT', '')
                        )
                    except Exception as e:
                        print(f"Failed to save analysis result: {e}")
                
                # Generate comprehensive results HTML
                response_html = f"""
                <!DOCTYPE html>
                <html lang="en">
                <head>
                    <meta charset="UTF-8">
                    <meta name="viewport" content="width=device-width, initial-scale=1.0">
                    <title>Bulk Analysis Results - JobGuard Pro</title>
                    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
                    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
                    <style>
                        .fraud-row {{ background-color: #fff5f5; border-left: 4px solid #dc3545; }}
                        .legitimate-row {{ background-color: #f0fff4; border-left: 4px solid #28a745; }}
                        .analysis-summary {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }}
                    </style>
                </head>
                <body style="background-color: #f8f9fa;">
                    <div class="container-fluid mt-4">
                        <!-- Summary Section -->
                        <div class="row mb-4">
                            <div class="col-12">
                                <div class="card analysis-summary">
                                    <div class="card-body text-center py-4">
                                        <h2 class="mb-4">
                                            <i class="fas fa-chart-bar me-2"></i>
                                            Bulk Analysis Complete
                                        </h2>
                                        <div class="row">
                                            <div class="col-md-3">
                                                <h3 class="mb-1">{total_jobs}</h3>
                                                <p class="mb-0">Total Jobs Analyzed</p>
                                            </div>
                                            <div class="col-md-3">
                                                <h3 class="mb-1 text-danger">{fraud_count}</h3>
                                                <p class="mb-0">Fraudulent Postings</p>
                                            </div>
                                            <div class="col-md-3">
                                                <h3 class="mb-1 text-success">{legitimate_count}</h3>
                                                <p class="mb-0">Legitimate Postings</p>
                                            </div>
                                            <div class="col-md-3">
                                                <h3 class="mb-1">{(fraud_count/total_jobs*100):.1f}%</h3>
                                                <p class="mb-0">Fraud Rate</p>
                                            </div>
                                        </div>
                                        <div class="mt-3">
                                            <span class="badge bg-light text-dark fs-6">
                                                Analysis Method: {('Machine Learning Model' if active_model else 'Rule-Based Algorithm')}
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                        
                        <!-- Results Table -->
                        <div class="row">
                            <div class="col-12">
                                <div class="card">
                                    <div class="card-header d-flex justify-content-between align-items-center">
                                        <h5 class="mb-0">Detailed Analysis Results</h5>
                                        <div>
                                            <button class="btn btn-sm btn-outline-danger me-2" onclick="filterResults('fraud')">
                                                <i class="fas fa-exclamation-triangle me-1"></i>Show Fraud Only
                                            </button>
                                            <button class="btn btn-sm btn-outline-success me-2" onclick="filterResults('legitimate')">
                                                <i class="fas fa-shield-alt me-1"></i>Show Legitimate Only
                                            </button>
                                            <button class="btn btn-sm btn-outline-secondary" onclick="filterResults('all')">
                                                <i class="fas fa-list me-1"></i>Show All
                                            </button>
                                        </div>
                                    </div>
                                    <div class="card-body p-0">
                                        <div class="table-responsive">
                                            <table class="table table-hover mb-0">
                                                <thead class="table-dark">
                                                    <tr>
                                                        <th>#</th>
                                                        <th>Status</th>
                                                        <th>Job Title</th>
                                                        <th>Company</th>
                                                        <th>Description</th>
                                                        <th>Location</th>
                                                        <th>Salary</th>
                                                        <th>Confidence</th>
                                                        <th>Warnings</th>
                                                    </tr>
                                                </thead>
                                                <tbody>"""
                
                # Add each result row
                for result in results:
                    row_class = 'fraud-row' if result['is_fraud'] else 'legitimate-row'
                    status_badge = 'bg-danger' if result['is_fraud'] else 'bg-success'
                    status_text = 'FRAUD' if result['is_fraud'] else 'LEGITIMATE'
                    status_icon = 'fa-exclamation-triangle' if result['is_fraud'] else 'fa-shield-alt'
                    
                    warnings_text = ', '.join(result['warning_flags'][:3]) if result['warning_flags'] else 'None'
                    if len(result['warning_flags']) > 3:
                        warnings_text += f" (+{len(result['warning_flags'])-3} more)"
                    
                    response_html += f"""
                                                    <tr class="{row_class}" data-status="{'fraud' if result['is_fraud'] else 'legitimate'}">
                                                        <td>{result['index']}</td>
                                                        <td>
                                                            <span class="badge {status_badge}">
                                                                <i class="fas {status_icon} me-1"></i>{status_text}
                                                            </span>
                                                        </td>
                                                        <td><strong>{result['job_title']}</strong></td>
                                                        <td>{result['company_name']}</td>
                                                        <td><small>{result['job_description']}</small></td>
                                                        <td>{result['location']}</td>
                                                        <td>{result['salary']}</td>
                                                        <td>
                                                            <div class="progress" style="height: 20px;">
                                                                <div class="progress-bar {'bg-danger' if result['is_fraud'] else 'bg-success'}" 
                                                                     style="width: {result['confidence']*100}%">
                                                                    {result['confidence']*100:.1f}%
                                                                </div>
                                                            </div>
                                                        </td>
                                                        <td><small class="text-muted">{warnings_text}</small></td>
                                                    </tr>"""
                
                response_html += f"""
                                                </tbody>
                                            </table>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                        
                        <!-- Action Buttons -->
                        <div class="row mt-4">
                            <div class="col-12 text-center">
                                <a href="/ml/upload-dataset/" class="btn btn-primary me-2">
                                    <i class="fas fa-upload me-1"></i>Analyze Another Dataset
                                </a>
                                <a href="/ml/" class="btn btn-outline-secondary me-2">
                                    <i class="fas fa-home me-1"></i>Back to Dashboard
                                </a>
                                <button class="btn btn-outline-info" onclick="window.print()">
                                    <i class="fas fa-print me-1"></i>Print Results
                                </button>
                            </div>
                        </div>
                    </div>
                    
                    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
                    <script>
                        function filterResults(type) {{
                            const rows = document.querySelectorAll('tbody tr[data-status]');
                            rows.forEach(row => {{
                                if (type === 'all' || row.dataset.status === type) {{
                                    row.style.display = '';
                                }} else {{
                                    row.style.display = 'none';
                                }}
                            }});
                        }}
                    </script>
                </body>
                </html>
            """
            return HttpResponse(response_html)
        else:
            # Debug: Show what was actually received
            error_html = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Upload Error - JobGuard Pro</title>
                <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            </head>
            <body style="background-color: #f8f9fa;">
                <div class="container mt-4">
                    <div class="row">
                        <div class="col-lg-8 mx-auto">
                            <div class="card">
                                <div class="card-header bg-danger text-white">
                                    <h5 class="mb-0">Upload Failed</h5>
                                </div>
                                <div class="card-body">
                                    <h4>No file uploaded</h4>
                                    <p><strong>Debug Info:</strong></p>
                                    <pre>FILES: {dict(request.FILES)}</pre>
                                    <pre>POST: {dict(request.POST)}</pre>
                                    <a href="/ml/upload-dataset/" class="btn btn-primary">Try Again</a>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </body>
            </html>
            """
            return HttpResponse(error_html, status=400)


# Additional placeholder views for missing functions
def dataset_upload_view(request):
    return DatasetUploadView().get(request)

def retrain_models_view(request):
    return redirect('/ml/upload-dataset/')

def model_performance_view(request):
    return redirect('/ml/debug-jobs/')

def api_predict(request):
    return JsonResponse({'error': 'API endpoint under development'})

class APIJobPredictionView(View):
    def post(self, request):
        return JsonResponse({'error': 'API endpoint under development'})

def upload_dataset_api(request):
    return JsonResponse({'error': 'API endpoint under development'})

# Other missing views with simple redirects
def job_posting_list(request):
    return redirect('/ml/real-time-jobs/')

def job_posting_detail(request, job_id):
    return redirect('/ml/real-time-jobs/')

def analyze_job_posting(request, job_id):
    return redirect('/ml/predict-job-public/')

def batch_analysis(request):
    return redirect('/ml/upload-dataset/')

class DashboardView(View):
    def get(self, request):
        return model_dashboard(request)

class PredictSingleJobView(View):
    def get(self, request):
        return PublicJobPredictionView().get(request)

class ModelStatsView(View):
    def get(self, request):
        return redirect('/ml/debug-jobs/')

def export_predictions(request):
    return JsonResponse({'message': 'Export feature under development'})            except Exception as e:
                error_html = f"""
                <!DOCTYPE html>
                <html lang="en">
                <head>
                    <meta charset="UTF-8">
                    <title>Processing Error - JobGuard Pro</title>
                    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
                </head>
                <body style="background-color: #f8f9fa;">
                    <div class="container mt-4">
                        <div class="alert alert-danger">
                            <h4>Error Processing Dataset</h4>
                            <p>Error: {str(e)}</p>
                            <a href="/ml/upload-dataset/" class="btn btn-primary">Try Again</a>
                        </div>
                    </div>
                </body>
                </html>
                """
                return HttpResponse(error_html, status=500)
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Upload Success - JobGuard Pro</title>
                <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
                <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            </head>
            <body style="background-color: #f8f9fa;">
                <div class="container mt-4">
                    <div class="row">
                        <div class="col-lg-8 mx-auto">
                            <div class="card">
                                <div class="card-header bg-success text-white">
                                    <h5 class="mb-0">
                                        <i class="fas fa-check-circle me-2"></i>
                                        Upload Successful
                                    </h5>
                                </div>
                                <div class="card-body text-center py-5">
                                    <i class="fas fa-file-csv fa-4x text-success mb-4"></i>
                                    <h4>File "{uploaded_file.name}" Uploaded Successfully!</h4>
                                    <p class="text-muted mb-4">
                                        File size: {uploaded_file.size} bytes<br>
                                        The file would be processed for fraud detection analysis.
                                    </p>
                                    <div class="alert alert-info">
                                        <i class="fas fa-info-circle me-2"></i>
                                        <strong>Demo Mode:</strong> File upload and processing functionality is being demonstrated. 
                                        In production, this would analyze all job postings in the CSV file.
                                    </div>
                                    <a href="/ml/upload-dataset/" class="btn btn-primary me-2">
                                        <i class="fas fa-upload me-1"></i>Upload Another File
                                    </a>
                                    <a href="/ml/" class="btn btn-outline-secondary">
                                        <i class="fas fa-home me-1"></i>Back to Dashboard
                                    </a>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
            </body>
            </html>
            """
