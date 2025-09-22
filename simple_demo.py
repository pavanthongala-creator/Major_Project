# Simple Django Demo Server
# Run with: python simple_demo.py

import os
import sys
from django.conf import settings
from django.http import HttpResponse
from django.shortcuts import render
from django.urls import path
from django.core.wsgi import get_wsgi_application
import django

# Configure Django settings
if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY='demo-key-for-testing',
        TEMPLATES=[{
            'BACKEND': 'django.template.backends.django.DjangoTemplates',
            'DIRS': [os.path.join(os.path.dirname(__file__), 'ml_models', 'templates')],
            'APP_DIRS': True,
            'OPTIONS': {
                'context_processors': [
                    'django.template.context_processors.debug',
                    'django.template.context_processors.request',
                    'django.contrib.auth.context_processors.auth',
                    'django.contrib.messages.context_processors.messages',
                ],
            },
        }],
        STATIC_URL='/static/',
        INSTALLED_APPS=[
            'django.contrib.auth',
            'django.contrib.contenttypes',
            'django.contrib.sessions',
            'django.contrib.messages',
            'django.contrib.staticfiles',
        ],
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=['*'],
    )

django.setup()

def dashboard_demo(request):
    """Simple dashboard view for demonstration"""
    context = {
        'total_realtime_jobs': 35,
        'realtime_legitimate': 28,
        'realtime_fraudulent': 7,
        'last_updated': 'Just now',
        'real_time_jobs': [
            {
                'title': 'Senior Python Developer',
                'company_name': 'TechCorp Inc.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Join our growing team...'
            },
            {
                'title': 'Data Entry Specialist',
                'company_name': 'QuickCash Solutions',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'description': 'Easy work from home...'
            },
            {
                'title': 'Software Engineer',
                'company_name': 'Microsoft',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Building the future...'
            },
            {
                'title': 'Marketing Manager',
                'company_name': 'Google',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Lead our marketing initiatives...'
            },
            {
                'title': 'Work From Home - Easy Money',
                'company_name': 'FastCash Ltd',
                'is_fraud': True,
                'fraud_prediction': 'Fraudulent',
                'description': 'Make $5000/week from home...'
            },
            {
                'title': 'Frontend Developer',
                'company_name': 'Apple Inc.',
                'is_fraud': False,
                'fraud_prediction': 'Legitimate',
                'description': 'Build amazing user interfaces...'
            }
        ]
    }
    
    # Load the standalone HTML template
    from django.http import HttpResponse
    from django.template import Template, Context
    
    with open('demo_dashboard.html', 'r', encoding='utf-8') as f:
        template_content = f.read()
    
    template = Template(template_content)
    html = template.render(Context(context))
    
    return HttpResponse(html)

# URL patterns
urlpatterns = [
    path('', dashboard_demo, name='dashboard'),
]

if __name__ == '__main__':
    from django.core.management import execute_from_command_line
    execute_from_command_line(['manage.py', 'runserver', '8001'])