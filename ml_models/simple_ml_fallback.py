"""
Simple ML Fallback System for JobGuard Pro
This provides fraud detection without requiring external ML libraries
"""

import re
import csv
import json
import os
from datetime import datetime
from collections import Counter


class SimpleFraudDetector:
    """Simple rule-based fraud detection system"""
    
    def __init__(self):
        self.fraud_keywords = [
            # Money-related red flags
            'easy money', 'make money fast', 'get rich quick', 'earn $', 
            'guaranteed income', 'no risk', 'quick profit', 'instant cash',
            
            # Work from home scams
            'work from home guaranteed', 'no experience needed', 
            'make thousands weekly', 'part time income', 'flexible schedule guaranteed',
            
            # MLM and pyramid schemes
            'pyramid scheme', 'multi level marketing', 'mlm', 'recruitment bonus',
            'downline', 'upline', 'matrix system', 'network marketing',
            
            # Payment red flags
            'send money', 'wire transfer', 'western union', 'money gram',
            'payment upfront', 'processing fee', 'activation fee',
            
            # Training/Kit scams
            'training fee', 'starter kit', 'membership fee', 'registration fee',
            'materials fee', 'setup cost', 'equipment purchase',
            
            # Urgency and pressure tactics
            'urgent', 'act now', 'limited time', 'expires soon', 'don\'t wait',
            'immediate start', 'today only', 'hurry', 'rush',
            
            # Too good to be true
            'no interview required', 'automatic approval', 'guaranteed acceptance',
            'no skills needed', 'anyone can do', 'no background check'
        ]
        
        self.legitimate_keywords = [
            # Professional terms
            'professional experience', 'qualifications required', 'background check',
            'interview process', 'competitive salary', 'benefits package',
            
            # Company legitimacy
            'established company', 'hr department', 'office location',
            'company website', 'employee handbook', 'performance review',
            
            # Job requirements
            'job requirements', 'education required', 'experience necessary',
            'skills needed', 'certification required', 'training provided'
        ]
    
    def analyze_text(self, text):
        """Analyze text for fraud indicators"""
        text_lower = text.lower()
        
        # Count fraud keywords
        fraud_score = 0
        found_fraud_keywords = []
        
        for keyword in self.fraud_keywords:
            if keyword in text_lower:
                fraud_score += 1
                found_fraud_keywords.append(keyword)
        
        # Count legitimate keywords
        legitimate_score = 0
        found_legitimate_keywords = []
        
        for keyword in self.legitimate_keywords:
            if keyword in text_lower:
                legitimate_score += 1
                found_legitimate_keywords.append(keyword)
        
        # Additional red flag patterns
        additional_flags = 0
        
        # Check for excessive money mentions
        money_pattern = r'\$[\d,]+|\d+\s*dollars|\d+k\s*per\s*(week|day|hour)'
        money_mentions = len(re.findall(money_pattern, text_lower))
        if money_mentions > 2:
            additional_flags += 2
        
        # Check for excessive caps
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        if caps_ratio > 0.3:
            additional_flags += 1
        
        # Check for excessive exclamation marks
        exclamation_count = text.count('!')
        if exclamation_count > 3:
            additional_flags += 1
        
        total_fraud_score = fraud_score + additional_flags
        
        # Determine prediction
        if total_fraud_score >= 3:
            prediction = 'FRAUD'
            confidence = min(0.95, 0.6 + (total_fraud_score * 0.05))
        elif legitimate_score >= 2 and total_fraud_score <= 1:
            prediction = 'LEGITIMATE'
            confidence = min(0.95, 0.7 + (legitimate_score * 0.05))
        elif total_fraud_score >= 2:
            prediction = 'FRAUD'
            confidence = min(0.85, 0.5 + (total_fraud_score * 0.05))
        else:
            prediction = 'LEGITIMATE'
            confidence = 0.6
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'fraud_score': total_fraud_score,
            'legitimate_score': legitimate_score,
            'fraud_keywords_found': found_fraud_keywords,
            'legitimate_keywords_found': found_legitimate_keywords,
            'additional_flags': additional_flags
        }
    
    def analyze_job(self, job_title, company_name, job_description, location='', salary=''):
        """Analyze a complete job posting"""
        # Combine all text
        combined_text = f"{job_title} {company_name} {job_description} {location} {salary}"
        
        # Get basic analysis
        analysis = self.analyze_text(combined_text)
        
        # Add job-specific checks
        company_flags = 0
        if not company_name or len(company_name.strip()) < 3:
            company_flags += 1
        
        # Check for vague company names
        vague_company_terms = ['llc', 'inc', 'corp', 'company', 'group', 'solutions']
        company_lower = company_name.lower() if company_name else ''
        if any(term in company_lower for term in vague_company_terms) and len(company_name.strip()) < 15:
            company_flags += 1
        
        # Check job title red flags
        title_flags = 0
        if job_title:
            title_lower = job_title.lower()
            title_red_flags = ['easy', 'quick', 'fast', 'guaranteed', 'no experience']
            title_flags = sum(1 for flag in title_red_flags if flag in title_lower)
        
        # Adjust prediction based on additional checks
        total_flags = analysis['fraud_score'] + company_flags + title_flags
        
        if total_flags >= 4:
            analysis['prediction'] = 'FRAUD'
            analysis['confidence'] = min(0.95, 0.7 + (total_flags * 0.05))
        
        # Add metadata
        analysis.update({
            'job_title': job_title,
            'company_name': company_name,
            'analyzed_at': datetime.now().isoformat(),
            'company_flags': company_flags,
            'title_flags': title_flags,
            'total_flags': total_flags
        })
        
        return analysis
    
    def process_dataset(self, csv_file_path):
        """Process a CSV dataset and return analysis results"""
        results = []
        
        try:
            with open(csv_file_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                
                for row in reader:
                    job_title = row.get('job_title', '')
                    company_name = row.get('company_name', '')
                    job_description = row.get('job_description', '')
                    location = row.get('location', '')
                    salary = row.get('salary', '')
                    
                    analysis = self.analyze_job(
                        job_title, company_name, job_description, location, salary
                    )
                    
                    results.append(analysis)
        
        except Exception as e:
            raise Exception(f"Error processing CSV file: {str(e)}")
        
        return results
    
    def get_dataset_statistics(self, results):
        """Generate statistics from analysis results"""
        total_jobs = len(results)
        fraud_jobs = sum(1 for r in results if r['prediction'] == 'FRAUD')
        legitimate_jobs = total_jobs - fraud_jobs
        
        fraud_rate = (fraud_jobs / total_jobs * 100) if total_jobs > 0 else 0
        
        # Get most common fraud keywords
        all_fraud_keywords = []
        for result in results:
            if result['prediction'] == 'FRAUD':
                all_fraud_keywords.extend(result['fraud_keywords_found'])
        
        common_fraud_keywords = Counter(all_fraud_keywords).most_common(10)
        
        # Calculate average confidence
        avg_confidence = sum(r['confidence'] for r in results) / total_jobs if total_jobs > 0 else 0
        
        return {
            'total_jobs': total_jobs,
            'fraud_jobs': fraud_jobs,
            'legitimate_jobs': legitimate_jobs,
            'fraud_rate': fraud_rate,
            'average_confidence': avg_confidence,
            'common_fraud_keywords': common_fraud_keywords,
            'processed_at': datetime.now().isoformat()
        }


def test_simple_detector():
    """Test the simple fraud detector"""
    detector = SimpleFraudDetector()
    
    # Test cases
    test_jobs = [
        {
            'job_title': 'Software Engineer',
            'company_name': 'TechCorp Inc',
            'job_description': 'We are looking for a skilled software engineer with Python experience. Competitive salary and benefits.',
            'expected': 'LEGITIMATE'
        },
        {
            'job_title': 'URGENT! Easy Money From Home - No Experience Required!',
            'company_name': 'QuickCash LLC',
            'job_description': 'Make $5000+ per week working from home! No experience needed! Send $99 for starter kit!',
            'expected': 'FRAUD'
        },
        {
            'job_title': 'Data Entry Work From Home',
            'company_name': 'HomeJobs',
            'job_description': 'Easy data entry work! Earn $500/day guaranteed! Pay $149 training fee to get started!',
            'expected': 'FRAUD'
        }
    ]
    
    print("Testing Simple Fraud Detector:")
    print("=" * 50)
    
    for i, job in enumerate(test_jobs, 1):
        result = detector.analyze_job(
            job['job_title'], 
            job['company_name'], 
            job['job_description']
        )
        
        print(f"\nTest {i}:")
        print(f"Job: {job['job_title']}")
        print(f"Company: {job['company_name']}")
        print(f"Prediction: {result['prediction']} (Expected: {job['expected']})")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Fraud Score: {result['fraud_score']}")
        
        # Check if prediction matches expected
        status = "✓ PASS" if result['prediction'] == job['expected'] else "✗ FAIL"
        print(f"Status: {status}")
        
        if result['fraud_keywords_found']:
            print(f"Fraud keywords found: {result['fraud_keywords_found']}")


if __name__ == '__main__':
    test_simple_detector()