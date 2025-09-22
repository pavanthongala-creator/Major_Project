#!/usr/bin/env python
"""
Job Fraud Detection Test Script
Usage: python test_job_fraud.py

This script allows you to test job postings for fraud detection
"""
import os
import sys
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
sys.path.append(os.path.dirname(__file__))
django.setup()

from ml_models.job_fraud_predictor import get_predictor

def test_job_posting():
    """Interactive job fraud testing"""
    predictor = get_predictor()
    
    if not predictor.is_loaded:
        print("❌ Error: Model not loaded. Please check model file.")
        return
    
    print("🔍 Job Fraud Detection Test")
    print("="*50)
    print(f"Model Accuracy: {predictor.accuracy:.1%}")
    print("="*50)
    
    while True:
        print("\n📝 Enter job details to test (or 'quit' to exit):")
        
        # Get job details from user
        title = input("Job Title: ").strip()
        if title.lower() == 'quit':
            break
            
        description = input("Job Description: ").strip()
        company = input("Company Name (optional): ").strip() or "Unknown Company"
        location = input("Location (optional): ").strip() or "Not specified"
        
        # Salary information
        try:
            salary_min = float(input("Minimum Salary (optional, 0 for none): ") or 0)
            salary_max = float(input("Maximum Salary (optional, 0 for none): ") or 0)
        except ValueError:
            salary_min = salary_max = 0
            
        # Experience level
        try:
            experience = int(input("Experience Level in years (optional, 0 for none): ") or 0)
        except ValueError:
            experience = 0
        
        # Employment type
        emp_types = ["Full-time", "Part-time", "Contract", "Temporary", "Internship"]
        print(f"Employment Type ({'/'.join(emp_types)}): ", end="")
        employment_type = input().strip() or "Full-time"
        
        # Remote work
        remote = input("Remote work? (y/n, default n): ").strip().lower() == 'y'
        
        # Prepare job data
        job_data = {
            'title': title,
            'description': description,
            'requirements': 'Standard requirements',
            'company_name': company,
            'location': location,
            'salary_min': salary_min,
            'salary_max': salary_max,
            'experience_level': experience,
            'employment_type': employment_type,
            'remote_work': remote,
            'benefits': 'Standard benefits',
            'department': 'General',
            'required_skills': 'Various',
            'education_level': "Bachelor's",
            'industry': 'General'
        }
        
        # Make prediction
        try:
            prediction, confidence = predictor.predict(job_data)
            
            print("\n" + "="*50)
            print("📊 FRAUD DETECTION RESULT")
            print("="*50)
            
            if prediction == 1:
                print("🚨 RESULT: POTENTIALLY FRAUDULENT")
                risk_level = "HIGH" if confidence > 0.8 else "MEDIUM" if confidence > 0.5 else "LOW"
                print(f"⚠️  Risk Level: {risk_level}")
                print(f"🎯 Confidence: {confidence:.1%}")
                print("\n⚠️  WARNING SIGNS TO WATCH FOR:")
                print("   • Requests for upfront payments")
                print("   • Unrealistic salary promises")
                print("   • Vague job descriptions")
                print("   • No legitimate company contact info")
                print("   • Poor grammar/spelling")
            else:
                print("✅ RESULT: APPEARS LEGITIMATE")
                print(f"🎯 Confidence: {confidence:.1%}")
                print("\n✅ POSITIVE INDICATORS:")
                print("   • Realistic salary range")
                print("   • Professional description")
                print("   • Clear requirements")
                print("   • Legitimate company information")
            
            print("="*50)
            
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
        
        print("\n" + "-"*30)

def test_sample_jobs():
    """Test with pre-defined sample jobs"""
    predictor = get_predictor()
    
    if not predictor.is_loaded:
        print("❌ Error: Model not loaded.")
        return
    
    print("🧪 Testing Sample Job Postings")
    print("="*50)
    
    # Sample jobs to test
    sample_jobs = [
        {
            'name': 'Legitimate Software Engineer Job',
            'data': {
                'title': 'Senior Software Engineer',
                'description': 'We are seeking a skilled software engineer to join our development team. You will work on building scalable web applications using Python, Django, and React. Strong problem-solving skills and experience with agile development required.',
                'requirements': "Bachelor's degree in Computer Science, 5+ years Python experience, Django framework knowledge",
                'company_name': 'TechCorp Solutions',
                'location': 'San Francisco, CA',
                'salary_min': 120000,
                'salary_max': 160000,
                'experience_level': 5,
                'employment_type': 'Full-time',
                'remote_work': True,
                'benefits': 'Health insurance, 401k, stock options',
                'department': 'Engineering',
                'required_skills': 'Python, Django, React, SQL',
                'education_level': "Bachelor's",
                'industry': 'Technology'
            }
        },
        {
            'name': 'Suspicious Work-from-Home Job',
            'data': {
                'title': 'EASY MONEY! Work from home - $5000/week guaranteed!',
                'description': 'Make HUGE money working from home! No experience needed! No skills required! Just follow our simple system and earn $5000+ every week! Send $99 for our exclusive training package and start earning TODAY!',
                'requirements': 'None! Just pay our training fee!',
                'company_name': 'EasyMoney Solutions LLC',
                'location': 'Work from anywhere!',
                'salary_min': 5000,
                'salary_max': 8000,
                'experience_level': 0,
                'employment_type': 'Flexible',
                'remote_work': True,
                'benefits': 'Get rich quick!',
                'department': 'Sales',
                'required_skills': 'None',
                'education_level': 'None',
                'industry': 'Work from Home'
            }
        },
        {
            'name': 'Legitimate Marketing Manager',
            'data': {
                'title': 'Marketing Manager',
                'description': 'Join our marketing team to develop and execute comprehensive marketing strategies. You will manage campaigns, analyze market trends, and collaborate with cross-functional teams to drive brand awareness and customer acquisition.',
                'requirements': "Bachelor's in Marketing or Business, 3+ years marketing experience, digital marketing knowledge",
                'company_name': 'Global Brands Inc',
                'location': 'Chicago, IL',
                'salary_min': 75000,
                'salary_max': 95000,
                'experience_level': 3,
                'employment_type': 'Full-time',
                'remote_work': False,
                'benefits': 'Health, dental, vision, PTO',
                'department': 'Marketing',
                'required_skills': 'Digital marketing, analytics, campaign management',
                'education_level': "Bachelor's",
                'industry': 'Marketing'
            }
        }
    ]
    
    for job in sample_jobs:
        print(f"\n📋 Testing: {job['name']}")
        print("-" * 40)
        
        try:
            prediction, confidence = predictor.predict(job['data'])
            
            status = "FRAUDULENT" if prediction == 1 else "LEGITIMATE"
            emoji = "🚨" if prediction == 1 else "✅"
            
            print(f"{emoji} Result: {status}")
            print(f"🎯 Confidence: {confidence:.1%}")
            print(f"📝 Title: {job['data']['title']}")
            print(f"🏢 Company: {job['data']['company_name']}")
            print(f"💰 Salary: ${job['data']['salary_min']:,} - ${job['data']['salary_max']:,}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n" + "="*50)

if __name__ == "__main__":
    print("🔍 Job Fraud Detection System")
    print("Choose an option:")
    print("1. Test your own job posting")
    print("2. Test sample job postings")
    print("3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        test_job_posting()
    elif choice == "2":
        test_sample_jobs()
    elif choice == "3":
        print("👋 Goodbye!")
    else:
        print("❌ Invalid choice. Running sample tests...")
        test_sample_jobs()