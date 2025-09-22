#!/usr/bin/env python
"""
Quick API Test for Job Fraud Detection
"""
import requests
import json

def test_job_api():
    """Test job fraud detection via API"""
    api_url = "http://localhost:8000/ml-models/api/job-prediction/"
    
    # Test cases
    test_jobs = [
        {
            "name": "Legitimate Job",
            "data": {
                "title": "Software Developer",
                "description": "Looking for a skilled developer to join our team. Work on exciting projects with modern technologies.",
                "requirements": "Bachelor's degree, 2+ years experience",
                "company_name": "Tech Solutions Inc",
                "location": "New York, NY",
                "salary_min": 80000,
                "salary_max": 110000,
                "experience_level": 2,
                "employment_type": "Full-time",
                "remote_work": False
            }
        },
        {
            "name": "Suspicious Job",
            "data": {
                "title": "Make $500/day from home!",
                "description": "Easy money! No experience needed! Just pay $50 to get started!",
                "requirements": "None! Just pay fee!",
                "company_name": "QuickCash LLC",
                "location": "Remote",
                "salary_min": 500,
                "salary_max": 1000,
                "experience_level": 0,
                "employment_type": "Flexible",
                "remote_work": True
            }
        }
    ]
    
    print("🌐 Testing API Endpoint...")
    print("="*40)
    
    for test_job in test_jobs:
        print(f"\n📋 Testing: {test_job['name']}")
        
        try:
            response = requests.post(api_url, json=test_job['data'])
            
            if response.status_code == 200:
                result = response.json()
                status = "FRAUDULENT" if result['is_fraud'] else "LEGITIMATE"
                emoji = "🚨" if result['is_fraud'] else "✅"
                
                print(f"{emoji} Prediction: {status}")
                print(f"🎯 Confidence: {result['confidence']:.1%}")
                print(f"⚠️  Risk Level: {result['risk_level']}")
            else:
                print(f"❌ API Error: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            print("❌ Connection error. Make sure Django server is running.")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_job_api()