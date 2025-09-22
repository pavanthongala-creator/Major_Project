# ml_models/fraud_detector.py
"""
Advanced fraud detection system for job postings
Real-time analysis without static data
"""
import re
import json
import math
from datetime import datetime
from typing import Dict, List, Tuple, Any
from urllib.parse import urlparse
import logging

logger = logging.getLogger(__name__)


class JobFraudDetector:
    """
    Intelligent fraud detection system using advanced pattern analysis
    """
    
    def __init__(self):
        self.setup_patterns()
        self.setup_scoring_weights()
    
    def setup_patterns(self):
        """Initialize fraud detection patterns"""
        
        # High-risk fraud indicators
        self.high_risk_patterns = [
            r'make.*\$?\d+.*week',
            r'easy.*money',
            r'work.*from.*home.*\$',
            r'no.*experience.*needed.*\$',
            r'urgent.*hire',
            r'immediate.*start.*high.*pay',
            r'guarantee.*income',
            r'earn.*\$\d+.*hour.*no.*experience',
            r'limited.*time.*offer',
            r'act.*now.*limited.*spots',
            r'too.*good.*to.*be.*true',
            r'pyramid.*scheme',
            r'multi.*level.*marketing',
            r'investment.*opportunity',
            r'cash.*advance',
            r'wire.*transfer',
            r'western.*union',
            r'money.*order',
            r'cashier.*check',
            r'processing.*fee',
            r'upfront.*payment',
            r'training.*fee',
            r'starter.*kit.*fee'
        ]
        
        # Medium-risk indicators
        self.medium_risk_patterns = [
            r'work.*from.*home',
            r'flexible.*schedule',
            r'part.*time.*high.*pay',
            r'entry.*level.*high.*salary',
            r'no.*interview.*required',
            r'immediate.*hiring',
            r'apply.*now.*urgent',
            r'limited.*positions',
            r'commission.*only',
            r'sales.*representative.*unlimited',
            r'customer.*service.*remote',
            r'data.*entry.*home',
            r'typing.*jobs',
            r'envelope.*stuffing',
            r'mystery.*shopper',
            r'survey.*taker',
            r'freelance.*writer.*high.*pay'
        ]
        
        # Legitimate job indicators
        self.legitimate_indicators = [
            r'benefits.*included',
            r'health.*insurance',
            r'401k.*retirement',
            r'paid.*vacation',
            r'career.*advancement',
            r'professional.*development',
            r'team.*environment',
            r'company.*culture',
            r'equal.*opportunity.*employer',
            r'drug.*test.*required',
            r'background.*check',
            r'references.*required',
            r'interview.*process',
            r'probationary.*period',
            r'salary.*range.*\$\d+.*-.*\$\d+',
            r'hourly.*rate.*\$\d+',
            r'full.*time.*position',
            r'established.*company',
            r'industry.*leader',
            r'fortune.*\d+.*company'
        ]
        
        # Suspicious contact patterns
        self.suspicious_contact_patterns = [
            r'contact.*via.*email.*only',
            r'no.*phone.*calls',
            r'text.*only.*communication',
            r'personal.*email.*address',
            r'gmail.*yahoo.*hotmail.*contact',
            r'po.*box.*only',
            r'no.*physical.*address'
        ]
        
        # Suspicious requirements
        self.suspicious_requirements = [
            r'no.*skills.*required',
            r'anyone.*can.*do',
            r'simple.*copy.*paste',
            r'just.*click.*links',
            r'forward.*emails',
            r'share.*on.*social.*media',
            r'recruit.*others',
            r'bring.*friends',
            r'family.*business'
        ]
    
    def setup_scoring_weights(self):
        """Setup scoring weights for different factors"""
        self.weights = {
            'high_risk_patterns': 15,
            'medium_risk_patterns': 8,
            'suspicious_contact': 12,
            'suspicious_requirements': 10,
            'salary_unrealistic': 20,
            'description_quality': 10,
            'company_legitimacy': 15,
            'contact_info_quality': 12,
            'grammar_quality': 8,
            'urgency_indicators': 10,
            'legitimate_indicators': -10  # Negative score (reduces fraud probability)
        }
    
    def analyze_job_posting(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Comprehensive analysis of job posting for fraud detection
        
        Args:
            job_data: Dictionary containing job posting information
                - title: Job title
                - description: Job description
                - company_name: Company name
                - location: Job location
                - salary_min: Minimum salary
                - salary_max: Maximum salary
                - requirements: Job requirements
                - benefits: Job benefits
                - contact_info: Contact information
        
        Returns:
            Dictionary with fraud analysis results
        """
        try:
            analysis_results = {
                'is_fraudulent': False,
                'confidence_score': 0.0,
                'risk_level': 'low',
                'fraud_indicators': [],
                'analysis_details': {},
                'recommendation': '',
                'processing_time': 0.0
            }
            
            start_time = datetime.now()
            
            # Extract and clean text data
            title = self.clean_text(job_data.get('title', ''))
            description = self.clean_text(job_data.get('description', ''))
            company_name = self.clean_text(job_data.get('company_name', ''))
            requirements = self.clean_text(job_data.get('requirements', ''))
            benefits = self.clean_text(job_data.get('benefits', ''))
            location = job_data.get('location', '')
            
            # Combine all text for analysis
            full_text = f"{title} {description} {requirements} {benefits}".lower()
            
            fraud_score = 0
            indicators = []
            details = {}
            
            # 1. Pattern-based analysis
            pattern_scores = self.analyze_patterns(full_text)
            fraud_score += pattern_scores['total_score']
            indicators.extend(pattern_scores['indicators'])
            details['pattern_analysis'] = pattern_scores
            
            # 2. Salary analysis
            salary_analysis = self.analyze_salary(
                job_data.get('salary_min'),
                job_data.get('salary_max'),
                title,
                description
            )
            fraud_score += salary_analysis['score']
            indicators.extend(salary_analysis['indicators'])
            details['salary_analysis'] = salary_analysis
            
            # 3. Description quality analysis
            desc_analysis = self.analyze_description_quality(description)
            fraud_score += desc_analysis['score']
            indicators.extend(desc_analysis['indicators'])
            details['description_analysis'] = desc_analysis
            
            # 4. Company legitimacy analysis
            company_analysis = self.analyze_company_legitimacy(company_name, location)
            fraud_score += company_analysis['score']
            indicators.extend(company_analysis['indicators'])
            details['company_analysis'] = company_analysis
            
            # 5. Contact information analysis
            contact_analysis = self.analyze_contact_info(job_data.get('contact_info', ''))
            fraud_score += contact_analysis['score']
            indicators.extend(contact_analysis['indicators'])
            details['contact_analysis'] = contact_analysis
            
            # 6. Grammar and language quality
            grammar_analysis = self.analyze_grammar_quality(full_text)
            fraud_score += grammar_analysis['score']
            indicators.extend(grammar_analysis['indicators'])
            details['grammar_analysis'] = grammar_analysis
            
            # 7. Urgency indicators
            urgency_analysis = self.analyze_urgency_indicators(full_text)
            fraud_score += urgency_analysis['score']
            indicators.extend(urgency_analysis['indicators'])
            details['urgency_analysis'] = urgency_analysis
            
            # Calculate final confidence score (0-1 scale)
            confidence_score = min(max(fraud_score / 100.0, 0.0), 0.99)
            
            # Determine risk level and recommendation
            if confidence_score >= 0.7:
                risk_level = 'high'
                is_fraudulent = True
                recommendation = "HIGH RISK: This job posting shows multiple fraud indicators. Avoid applying and report if possible."
            elif confidence_score >= 0.4:
                risk_level = 'medium'
                is_fraudulent = False  # Suspicious but not definitively fraudulent
                recommendation = "MEDIUM RISK: This job posting has some concerning elements. Research the company thoroughly before applying."
            else:
                risk_level = 'low'
                is_fraudulent = False
                recommendation = "LOW RISK: This job posting appears legitimate, but always verify company details before sharing personal information."
            
            # Processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            analysis_results.update({
                'is_fraudulent': is_fraudulent,
                'confidence_score': confidence_score,
                'risk_level': risk_level,
                'fraud_indicators': list(set(indicators)),  # Remove duplicates
                'analysis_details': details,
                'recommendation': recommendation,
                'processing_time': processing_time
            })
            
            return analysis_results
            
        except Exception as e:
            logger.error(f"Error in fraud analysis: {str(e)}")
            return {
                'is_fraudulent': False,
                'confidence_score': 0.0,
                'risk_level': 'unknown',
                'fraud_indicators': ['Analysis error occurred'],
                'analysis_details': {'error': str(e)},
                'recommendation': 'Unable to analyze this job posting due to technical issues.',
                'processing_time': 0.0
            }
    
    def analyze_patterns(self, text: str) -> Dict[str, Any]:
        """Analyze text for fraud patterns"""
        score = 0
        indicators = []
        
        # Check high-risk patterns
        high_risk_count = 0
        for pattern in self.high_risk_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                high_risk_count += 1
                indicators.append(f"Contains high-risk language: '{pattern.replace('.*', ' ')}'")
        
        score += high_risk_count * self.weights['high_risk_patterns']
        
        # Check medium-risk patterns
        medium_risk_count = 0
        for pattern in self.medium_risk_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                medium_risk_count += 1
                indicators.append(f"Contains suspicious language: '{pattern.replace('.*', ' ')}'")
        
        score += medium_risk_count * self.weights['medium_risk_patterns']
        
        # Check suspicious contact patterns
        contact_issues = 0
        for pattern in self.suspicious_contact_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                contact_issues += 1
                indicators.append(f"Suspicious contact method: '{pattern.replace('.*', ' ')}'")
        
        score += contact_issues * self.weights['suspicious_contact']
        
        # Check suspicious requirements
        req_issues = 0
        for pattern in self.suspicious_requirements:
            if re.search(pattern, text, re.IGNORECASE):
                req_issues += 1
                indicators.append(f"Unrealistic job requirements: '{pattern.replace('.*', ' ')}'")
        
        score += req_issues * self.weights['suspicious_requirements']
        
        # Check for legitimate indicators (reduces score)
        legitimate_count = 0
        for pattern in self.legitimate_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                legitimate_count += 1
        
        score += legitimate_count * self.weights['legitimate_indicators']
        
        return {
            'total_score': score,
            'indicators': indicators,
            'high_risk_matches': high_risk_count,
            'medium_risk_matches': medium_risk_count,
            'legitimate_matches': legitimate_count
        }
    
    def analyze_salary(self, salary_min, salary_max, title: str, description: str) -> Dict[str, Any]:
        """Analyze salary information for realism"""
        score = 0
        indicators = []
        
        try:
            # Extract salary mentions from text
            salary_mentions = re.findall(r'\$(\d+(?:,\d+)*)', description.lower())
            
            if salary_min and salary_max:
                salary_range = salary_max - salary_min
                avg_salary = (salary_min + salary_max) / 2
                
                # Check for unrealistic salaries
                if avg_salary > 200000 and 'entry level' in (title + description).lower():
                    score += self.weights['salary_unrealistic']
                    indicators.append("Unrealistically high salary for entry-level position")
                
                if avg_salary < 15000 and 'full time' in (title + description).lower():
                    score += self.weights['salary_unrealistic'] * 0.5
                    indicators.append("Unrealistically low salary for full-time position")
                
                # Check for extreme salary ranges
                if salary_range > avg_salary:
                    score += 5
                    indicators.append("Extremely wide salary range may indicate uncertainty")
            
            # Check for salary promises in descriptions that are unrealistic
            hourly_promises = re.findall(r'\$(\d+).*per.*hour', description.lower())
            for hourly in hourly_promises:
                if int(hourly) > 50 and 'no experience' in description.lower():
                    score += self.weights['salary_unrealistic']
                    indicators.append(f"Unrealistic hourly rate (${hourly}/hour) for no experience required")
            
            weekly_promises = re.findall(r'\$(\d+(?:,\d+)*).*per.*week', description.lower())
            for weekly in weekly_promises:
                weekly_amount = int(weekly.replace(',', ''))
                if weekly_amount > 2000 and 'part time' in description.lower():
                    score += self.weights['salary_unrealistic']
                    indicators.append(f"Unrealistic weekly earnings (${weekly}/week) for part-time work")
            
        except (ValueError, TypeError):
            pass
        
        return {
            'score': score,
            'indicators': indicators
        }
    
    def analyze_description_quality(self, description: str) -> Dict[str, Any]:
        """Analyze description quality and completeness"""
        score = 0
        indicators = []
        
        if not description or len(description.strip()) < 50:
            score += self.weights['description_quality']
            indicators.append("Job description is too short or missing")
            return {'score': score, 'indicators': indicators}
        
        word_count = len(description.split())
        
        # Very short descriptions are suspicious
        if word_count < 25:
            score += self.weights['description_quality'] * 0.8
            indicators.append("Job description is unusually brief")
        
        # Check for vague descriptions
        vague_words = ['various', 'multiple', 'different', 'miscellaneous', 'general']
        vague_count = sum(1 for word in vague_words if word in description.lower())
        if vague_count > 3:
            score += 5
            indicators.append("Job description is vague and lacks specific details")
        
        # Check for missing key information
        if 'responsibilities' not in description.lower() and 'duties' not in description.lower():
            score += 3
            indicators.append("Missing job responsibilities or duties")
        
        if 'qualifications' not in description.lower() and 'requirements' not in description.lower():
            score += 3
            indicators.append("Missing job qualifications or requirements")
        
        return {
            'score': score,
            'indicators': indicators,
            'word_count': word_count
        }
    
    def analyze_company_legitimacy(self, company_name: str, location: str) -> Dict[str, Any]:
        """Analyze company name and location for legitimacy"""
        score = 0
        indicators = []
        
        if not company_name or len(company_name.strip()) < 3:
            score += self.weights['company_legitimacy']
            indicators.append("Company name is missing or too short")
            return {'score': score, 'indicators': indicators}
        
        company_lower = company_name.lower()
        
        # Check for generic or suspicious company names
        generic_terms = ['company', 'corporation', 'business', 'enterprise', 'group', 'team']
        if any(term in company_lower for term in generic_terms) and len(company_name.split()) <= 2:
            score += 8
            indicators.append("Company name appears generic or vague")
        
        # Check for numbers in company names (sometimes suspicious)
        if re.search(r'\d{3,}', company_name):
            score += 3
            indicators.append("Company name contains unusual number sequences")
        
        # Check location
        if not location or location.lower() in ['remote', 'work from home', 'anywhere', 'online']:
            score += 2
            indicators.append("No specific physical location provided")
        
        return {
            'score': score,
            'indicators': indicators
        }
    
    def analyze_contact_info(self, contact_info: str) -> Dict[str, Any]:
        """Analyze contact information quality"""
        score = 0
        indicators = []
        
        if not contact_info:
            return {'score': 0, 'indicators': []}
        
        contact_lower = contact_info.lower()
        
        # Check for personal email services
        personal_emails = ['gmail', 'yahoo', 'hotmail', 'outlook', 'aol']
        if any(service in contact_lower for service in personal_emails):
            score += self.weights['contact_info_quality'] * 0.5
            indicators.append("Uses personal email service instead of company domain")
        
        # Check for phone number presence
        phone_pattern = r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'
        if not re.search(phone_pattern, contact_info):
            score += 3
            indicators.append("No phone number provided")
        
        return {
            'score': score,
            'indicators': indicators
        }
    
    def analyze_grammar_quality(self, text: str) -> Dict[str, Any]:
        """Analyze grammar and language quality"""
        score = 0
        indicators = []
        
        # Count capitalization errors
        sentences = text.split('.')
        cap_errors = 0
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and not sentence[0].isupper():
                cap_errors += 1
        
        if cap_errors > len(sentences) * 0.3:
            score += self.weights['grammar_quality'] * 0.5
            indicators.append("Multiple capitalization errors")
        
        # Check for excessive punctuation
        if text.count('!') > 5 or text.count('?') > 3:
            score += 3
            indicators.append("Excessive use of exclamation marks or question marks")
        
        # Check for spelling errors (basic)
        common_errors = ['recieve', 'seperate', 'definately', 'occured', 'begining']
        error_count = sum(1 for error in common_errors if error in text.lower())
        if error_count > 0:
            score += error_count * 2
            indicators.append("Contains common spelling errors")
        
        return {
            'score': score,
            'indicators': indicators
        }
    
    def analyze_urgency_indicators(self, text: str) -> Dict[str, Any]:
        """Analyze urgency and pressure tactics"""
        score = 0
        indicators = []
        
        urgency_patterns = [
            r'urgent.*hire',
            r'immediate.*start',
            r'limited.*time',
            r'act.*now',
            r'apply.*today',
            r'don.*t.*wait',
            r'hurry.*limited',
            r'first.*come.*first.*serve',
            r'only.*\d+.*spots'
        ]
        
        urgency_count = 0
        for pattern in urgency_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                urgency_count += 1
        
        if urgency_count > 2:
            score += self.weights['urgency_indicators']
            indicators.append("Uses multiple pressure tactics and urgency language")
        elif urgency_count > 0:
            score += 3
            indicators.append("Uses urgency language to pressure quick decisions")
        
        return {
            'score': score,
            'indicators': indicators,
            'urgency_count': urgency_count
        }
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.,!?$()-]', '', text)
        
        return text.strip()
    
    def get_fraud_probability(self, analysis_result: Dict[str, Any]) -> float:
        """Convert analysis to probability score"""
        return analysis_result.get('confidence_score', 0.0)
    
    def generate_detailed_report(self, analysis_result: Dict[str, Any]) -> str:
        """Generate human-readable detailed report"""
        confidence = analysis_result['confidence_score']
        risk_level = analysis_result['risk_level']
        indicators = analysis_result['fraud_indicators']
        
        report = f"Fraud Analysis Report\n"
        report += f"=" * 50 + "\n"
        report += f"Risk Level: {risk_level.upper()}\n"
        report += f"Confidence Score: {confidence:.1%}\n"
        report += f"Recommendation: {analysis_result['recommendation']}\n\n"
        
        if indicators:
            report += "Fraud Indicators Found:\n"
            for i, indicator in enumerate(indicators[:10], 1):  # Limit to top 10
                report += f"{i}. {indicator}\n"
        else:
            report += "No significant fraud indicators found.\n"
        
        report += f"\nProcessing Time: {analysis_result['processing_time']:.3f} seconds\n"
        
        return report