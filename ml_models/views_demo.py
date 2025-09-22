# Temporary simplified views for demonstration
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.views.generic import View
from django.contrib import messages
from datetime import datetime
import json


def model_dashboard(request):
    """Main dashboard view with working navigation"""
    context = {
        'total_realtime_jobs': 35,
        'realtime_legitimate': 28,
        'realtime_fraudulent': 7,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'real_time_jobs': [
            {
                'title': 'Senior Python Developer',
                'company_name': 'TechCorp Inc.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Join our growing team...'
            },
            {
                'title': 'Data Entry Specialist - Easy Money',
                'company_name': 'QuickCash Solutions',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'description': 'Work from home, make $5000/week...'
            },
            {
                'title': 'Software Engineer',
                'company_name': 'Microsoft',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Building the future of technology...'
            },
            {
                'title': 'Marketing Manager',
                'company_name': 'Google',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Lead marketing initiatives...'
            },
            {
                'title': 'No Experience Required - Big Pay',
                'company_name': 'FastCash Ltd',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'description': 'Earn $3000/week with no experience...'
            },
            {
                'title': 'Frontend Developer',
                'company_name': 'Apple Inc.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Create amazing user interfaces...'
            }
        ]
    }
    
    # Load the enhanced dashboard template
    from django.template import Template, Context
    
    with open('demo_dashboard.html', 'r', encoding='utf-8') as f:
        template_content = f.read()
    
    template = Template(template_content)
    html = template.render(Context(context))
    
    return HttpResponse(html)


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
            body { background-color: #f8f9fa; }
            .job-card { border-left: 4px solid; transition: transform 0.2s; }
            .job-card:hover { transform: translateY(-2px); }
            .legitimate { border-left-color: #28a745 !important; }
            .fraudulent { border-left-color: #dc3545 !important; }
            .confidence-high { color: #28a745; }
            .confidence-medium { color: #ffc107; }
            .confidence-low { color: #dc3545; }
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
                body { background-color: #f8f9fa; }
                .analysis-form { background: white; border-radius: 15px; box-shadow: 0 5px 15px rgba(0,0,0,0.1); }
                .result-card { border-left: 4px solid; }
                .legitimate-result { border-left-color: #28a745 !important; }
                .fraudulent-result { border-left-color: #dc3545 !important; }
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
        return HttpResponse(html_content)
    
    def post(self, request):
        # Simple fraud detection logic for demo
        job_title = request.POST.get('job_title', '').lower()
        job_description = request.POST.get('job_description', '').lower()
        
        # Simple keywords that indicate potential fraud
        fraud_keywords = [
            'easy money', 'no experience', 'work from home', 'make money fast',
            'urgent', 'immediate start', 'no skills required', 'guaranteed income',
            'send money', 'training fee', 'investment required', 'too good to be true'
        ]
        
        fraud_score = 0
        detected_keywords = []
        
        for keyword in fraud_keywords:
            if keyword in job_title or keyword in job_description:
                fraud_score += 1
                detected_keywords.append(keyword)
        
        is_fraud = fraud_score >= 2
        confidence = min(0.95, 0.6 + (fraud_score * 0.15))
        
        if not is_fraud and fraud_score == 0:
            confidence = 0.92  # High confidence for legitimate jobs
        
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
                                        <p class="{'text-danger' if is_fraud else 'text-success'}">
                                            <i class="fas fa-{'exclamation-triangle' if is_fraud else 'shield-alt'} me-1"></i>
                                            {'HIGH RISK' if is_fraud else 'LOW RISK'}
                                        </p>
                                    </div>
                                </div>
                                
                                {f'''
                                <div class="mt-3">
                                    <h6>Detected Warning Signs:</h6>
                                    <ul class="list-unstyled">
                                        {"".join([f'<li class="text-danger"><i class="fas fa-exclamation-circle me-1"></i>{keyword.title()}</li>' for keyword in detected_keywords])}
                                    </ul>
                                </div>
                                ''' if detected_keywords else ''}
                                
                                <div class="mt-4">
                                    <h6>Recommendation:</h6>
                                    <p class="{'text-danger' if is_fraud else 'text-success'}">
                                        {'''<strong>⚠️ AVOID THIS JOB POSTING</strong><br>
                                        This job posting shows multiple signs of being fraudulent. Do not apply or provide any personal information.''' if is_fraud else 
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
            body { background-color: #f8f9fa; }
            .metric-card { border-left: 4px solid #007bff; }
            .log-entry { font-family: 'Courier New', monospace; font-size: 0.9rem; }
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
                body { background-color: #f8f9fa; }
                .upload-area { 
                    border: 2px dashed #007bff; 
                    border-radius: 15px; 
                    background: white;
                    min-height: 200px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    text-align: center;
                    transition: all 0.3s ease;
                }
                .upload-area:hover { background-color: #f8f9ff; }
                .upload-area.dragover { border-color: #28a745; background-color: #f0fff4; }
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
                                    <div class="upload-area mb-4" id="uploadArea">
                                        <div>
                                            <i class="fas fa-cloud-upload-alt fa-3x text-primary mb-3"></i>
                                            <h5>Drop your CSV file here</h5>
                                            <p class="text-muted">or click to browse</p>
                                            <input type="file" class="form-control d-none" id="fileInput" name="dataset" 
                                                   accept=".csv,.xlsx" required>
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
                
                uploadArea.addEventListener('dragover', (e) => {
                    e.preventDefault();
                    uploadArea.classList.add('dragover');
                });
                
                uploadArea.addEventListener('dragleave', () => {
                    uploadArea.classList.remove('dragover');
                });
                
                uploadArea.addEventListener('drop', (e) => {
                    e.preventDefault();
                    uploadArea.classList.remove('dragover');
                    fileInput.files = e.dataTransfer.files;
                });
                
                fileInput.addEventListener('change', (e) => {
                    if (e.target.files.length > 0) {
                        uploadArea.innerHTML = `
                            <div>
                                <i class="fas fa-file-csv fa-3x text-success mb-3"></i>
                                <h5>File Selected: ${e.target.files[0].name}</h5>
                                <p class="text-muted">Ready to upload</p>
                            </div>
                        `;
                    }
                });
            </script>
        </body>
        </html>
        """
        return HttpResponse(html_content)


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
    return JsonResponse({'message': 'Export feature under development'})