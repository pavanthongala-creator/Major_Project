#!/usr/bin/env python
"""
Quick test to verify the login and dashboard functionality
"""
import os
import sys
import django
from django.test import Client

# Set up Django
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from authentication.models import User

def test_dashboard_access():
    """Test that the dashboard pages work correctly"""
    print("🧪 Testing Dashboard Access...")
    
    try:
        # Clean up and create a test user
        User.objects.filter(email='test@jobguard.com').delete()
        
        user = User.objects.create_user(
            username='testuser',
            email='test@jobguard.com',
            password='testpass123',
            first_name='Test',
            last_name='User',
            role='job_seeker'
        )
        
        # Create a test client
        client = Client()
        
        # Test login
        login_response = client.post('/login/', {
            'username': 'test@jobguard.com',
            'password': 'testpass123'
        })
        
        print(f"Login status code: {login_response.status_code}")
        
        # Test job seeker dashboard access
        dashboard_response = client.get('/dashboard/job-seeker/')
        print(f"Job Seeker Dashboard status code: {dashboard_response.status_code}")
        
        if dashboard_response.status_code == 200:
            print("✅ Job Seeker Dashboard loads successfully!")
            return True
        else:
            print(f"❌ Dashboard failed with status {dashboard_response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    test_dashboard_access()