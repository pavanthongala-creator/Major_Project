# ml_models/preprocessing.py
"""
Data preprocessing pipeline for job posting analysis
"""
import re
import string
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# NLP libraries (will be installed)
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import WordNetLemmatizer, PorterStemmer
    from nltk.chunk import ne_chunk
    from nltk.tag import pos_tag
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


class JobPostingPreprocessor:
    """
    Comprehensive preprocessing pipeline for job posting data
    """
    
    def __init__(self):
        self.setup_nltk()
        self.setup_spacy()
        self.fraud_keywords = self.load_fraud_keywords()
        self.legitimate_keywords = self.load_legitimate_keywords()
        self.currency_patterns = self.setup_currency_patterns()
        self.contact_patterns = self.setup_contact_patterns()
        
    def setup_nltk(self):
        """Setup NLTK resources"""
        if NLTK_AVAILABLE:
            try:
                # Download required NLTK data
                nltk_downloads = [
                    'punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger',
                    'maxent_ne_chunker', 'words', 'vader_lexicon'
                ]
                for item in nltk_downloads:
                    try:
                        nltk.data.find(f'tokenizers/{item}')
                    except LookupError:
                        nltk.download(item, quiet=True)
                
                self.stop_words = set(stopwords.words('english'))
                self.lemmatizer = WordNetLemmatizer()
                self.stemmer = PorterStemmer()
            except Exception as e:
                print(f"NLTK setup error: {e}")
                self.stop_words = set()
        else:
            self.stop_words = set()
    
    def setup_spacy(self):
        """Setup spaCy model"""
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("SpaCy English model not found. Install with: python -m spacy download en_core_web_sm")
                self.nlp = None
        else:
            self.nlp = None
    
    def load_fraud_keywords(self) -> List[str]:
        """Load fraud-indicating keywords"""
        return [
            # Payment/Money related fraud indicators
            'wire transfer', 'western union', 'moneygram', 'bitcoin', 'cryptocurrency',
            'cash advance', 'processing fee', 'administrative fee', 'training fee',
            'equipment fee', 'background check fee', 'credit check fee',
            
            # Work from home scams
            'envelope stuffing', 'data entry from home', 'easy money', 'no experience required',
            'work from home guaranteed', 'make money fast', 'get rich quick',
            
            # Contact information red flags
            'gmail', 'yahoo', 'hotmail', 'outlook', 'personal email',
            
            # Urgency and pressure tactics
            'urgent', 'immediate start', 'act now', 'limited time', 'hurry',
            'don\'t miss out', 'once in a lifetime',
            
            # Vague descriptions
            'various duties', 'other duties as assigned', 'flexible schedule',
            'be your own boss', 'unlimited earning potential',
            
            # Pyramid scheme indicators
            'recruit others', 'build your team', 'network marketing', 'multi-level',
            'referral bonus', 'passive income',
            
            # Poor grammar indicators (will be detected separately)
            'recieve', 'seperate', 'definately', 'occured', 'accomodate'
        ]
    
    def load_legitimate_keywords(self) -> List[str]:
        """Load legitimate job-indicating keywords"""
        return [
            # Professional terms
            'experience required', 'qualifications', 'requirements', 'responsibilities',
            'benefits package', 'health insurance', '401k', 'vacation days',
            'professional development', 'career growth', 'training provided',
            
            # Legitimate company indicators
            'equal opportunity employer', 'eoe', 'drug-free workplace',
            'background check', 'references required', 'portfolio required',
            
            # Professional skills
            'bachelor\'s degree', 'master\'s degree', 'certification required',
            'years of experience', 'proven track record', 'demonstrated ability',
            
            # Legitimate job types
            'full-time', 'part-time', 'contract', 'permanent', 'temporary',
            'remote work', 'hybrid work', 'on-site work'
        ]
    
    def setup_currency_patterns(self) -> Dict[str, str]:
        """Setup currency and salary detection patterns"""
        return {
            'usd': r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?',
            'hourly': r'\$\s*\d+(?:\.\d{2})?\s*(?:per\s+hour|\/hour|hr)',
            'annual': r'\$\s*\d+(?:,\d{3})*(?:k|K)?\s*(?:per\s+year|\/year|annually)',
            'range': r'\$\s*\d+(?:,\d{3})*\s*-\s*\$\s*\d+(?:,\d{3})*',
            'unrealistic_high': r'\$\s*(?:[5-9]\d{4,}|[1-9]\d{5,})',  # $50,000+ per hour type scams
            'unrealistic_low': r'\$\s*[0-4](?:\.\d{2})?\s*(?:per\s+hour|\/hour)'  # Below minimum wage
        }
    
    def setup_contact_patterns(self) -> Dict[str, str]:
        """Setup contact information patterns"""
        return {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})',
            'personal_email_domains': r'@(?:gmail|yahoo|hotmail|outlook|aol|icloud)\.com',
            'suspicious_phone': r'(?:555-0100|555-0101|555-0102)',  # Common fake numbers
        }
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\@\#\$\%\&\*\(\)]', ' ', text)
        
        return text
    
    def extract_text_features(self, text: str) -> Dict[str, Any]:
        """Extract comprehensive text features"""
        if not isinstance(text, str) or not text.strip():
            return self._empty_text_features()
        
        cleaned_text = self.clean_text(text)
        features = {}
        
        # Basic text statistics
        features.update(self._basic_text_stats(text, cleaned_text))
        
        # Keyword analysis
        features.update(self._keyword_analysis(cleaned_text))
        
        # Language quality features
        features.update(self._language_quality_features(text))
        
        # Contact information features
        features.update(self._contact_info_features(text))
        
        # Salary and currency features
        features.update(self._salary_features(text))
        
        # Sentiment and emotion features
        features.update(self._sentiment_features(text))
        
        # Named entity features
        features.update(self._named_entity_features(text))
        
        return features
    
    def _empty_text_features(self) -> Dict[str, Any]:
        """Return empty features for null/empty text"""
        return {
            'char_count': 0, 'word_count': 0, 'sentence_count': 0,
            'avg_word_length': 0, 'avg_sentence_length': 0,
            'fraud_keyword_count': 0, 'legitimate_keyword_count': 0,
            'fraud_score': 0, 'grammar_error_count': 0,
            'has_email': False, 'has_phone': False, 'has_personal_email': False,
            'has_salary_info': False, 'has_unrealistic_salary': False,
            'sentiment_polarity': 0, 'sentiment_subjectivity': 0,
            'has_named_entities': False, 'urgency_score': 0
        }
    
    def _basic_text_stats(self, original_text: str, cleaned_text: str) -> Dict[str, float]:
        """Calculate basic text statistics"""
        words = cleaned_text.split()
        sentences = sent_tokenize(original_text) if NLTK_AVAILABLE else original_text.split('.')
        
        return {
            'char_count': len(original_text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': np.mean([len(word) for word in words]) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
            'uppercase_ratio': sum(1 for c in original_text if c.isupper()) / len(original_text) if original_text else 0,
            'punctuation_ratio': sum(1 for c in original_text if c in string.punctuation) / len(original_text) if original_text else 0
        }
    
    def _keyword_analysis(self, text: str) -> Dict[str, float]:
        """Analyze fraud and legitimate keywords"""
        fraud_count = sum(1 for keyword in self.fraud_keywords if keyword in text)
        legitimate_count = sum(1 for keyword in self.legitimate_keywords if keyword in text)
        
        total_keywords = fraud_count + legitimate_count
        fraud_score = fraud_count / total_keywords if total_keywords > 0 else 0
        
        return {
            'fraud_keyword_count': fraud_count,
            'legitimate_keyword_count': legitimate_count,
            'fraud_score': fraud_score,
            'keyword_density': total_keywords / len(text.split()) if text.split() else 0
        }
    
    def _language_quality_features(self, text: str) -> Dict[str, float]:
        """Analyze language quality and grammar"""
        features = {
            'grammar_error_count': 0,
            'spelling_error_count': 0,
            'readability_score': 0
        }
        
        # Simple grammar error detection
        grammar_errors = [
            r'\bi\s', r'\byou\s+is\b', r'\btheir\s+is\b',
            r'\brecieve\b', r'\bseperate\b', r'\bdefinately\b'
        ]
        
        for pattern in grammar_errors:
            features['grammar_error_count'] += len(re.findall(pattern, text, re.IGNORECASE))
        
        # Check for all caps (usually spam indicator)
        features['all_caps_ratio'] = len(re.findall(r'\b[A-Z]{3,}\b', text)) / len(text.split()) if text.split() else 0
        
        return features
    
    def _contact_info_features(self, text: str) -> Dict[str, Any]:
        """Extract contact information features"""
        features = {}
        
        # Email detection
        email_matches = re.findall(self.contact_patterns['email'], text)
        features['has_email'] = len(email_matches) > 0
        features['email_count'] = len(email_matches)
        
        # Personal email domain detection
        personal_email_matches = re.findall(self.contact_patterns['personal_email_domains'], text)
        features['has_personal_email'] = len(personal_email_matches) > 0
        
        # Phone number detection
        phone_matches = re.findall(self.contact_patterns['phone'], text)
        features['has_phone'] = len(phone_matches) > 0
        features['phone_count'] = len(phone_matches)
        
        # Suspicious phone detection
        suspicious_phone_matches = re.findall(self.contact_patterns['suspicious_phone'], text)
        features['has_suspicious_phone'] = len(suspicious_phone_matches) > 0
        
        return features
    
    def _salary_features(self, text: str) -> Dict[str, Any]:
        """Extract salary and compensation features"""
        features = {}
        
        # Salary information detection
        salary_patterns = ['salary', 'compensation', 'pay', 'wage', '$', 'dollar']
        features['has_salary_info'] = any(pattern in text.lower() for pattern in salary_patterns)
        
        # Currency detection
        usd_matches = re.findall(self.currency_patterns['usd'], text)
        features['has_currency_info'] = len(usd_matches) > 0
        
        # Unrealistic salary detection
        unrealistic_high = re.findall(self.currency_patterns['unrealistic_high'], text)
        unrealistic_low = re.findall(self.currency_patterns['unrealistic_low'], text)
        features['has_unrealistic_salary'] = len(unrealistic_high) > 0 or len(unrealistic_low) > 0
        
        # Salary range detection
        range_matches = re.findall(self.currency_patterns['range'], text)
        features['has_salary_range'] = len(range_matches) > 0
        
        return features
    
    def _sentiment_features(self, text: str) -> Dict[str, float]:
        """Extract sentiment and emotional features"""
        features = {
            'sentiment_polarity': 0,
            'sentiment_subjectivity': 0,
            'urgency_score': 0
        }
        
        if TEXTBLOB_AVAILABLE:
            try:
                blob = TextBlob(text)
                features['sentiment_polarity'] = blob.sentiment.polarity
                features['sentiment_subjectivity'] = blob.sentiment.subjectivity
            except Exception:
                pass
        
        # Urgency indicators
        urgency_words = [
            'urgent', 'immediate', 'asap', 'hurry', 'rush', 'quickly',
            'act now', 'limited time', 'expires soon', 'don\'t wait'
        ]
        urgency_count = sum(1 for word in urgency_words if word in text.lower())
        features['urgency_score'] = urgency_count / len(text.split()) if text.split() else 0
        
        return features
    
    def _named_entity_features(self, text: str) -> Dict[str, Any]:
        """Extract named entity features"""
        features = {
            'has_named_entities': False,
            'person_count': 0,
            'organization_count': 0,
            'location_count': 0
        }
        
        if self.nlp:
            try:
                doc = self.nlp(text)
                entities = doc.ents
                features['has_named_entities'] = len(entities) > 0
                
                for ent in entities:
                    if ent.label_ in ['PERSON']:
                        features['person_count'] += 1
                    elif ent.label_ in ['ORG']:
                        features['organization_count'] += 1
                    elif ent.label_ in ['GPE', 'LOC']:
                        features['location_count'] += 1
            except Exception:
                pass
        
        return features
    
    def extract_company_features(self, company_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from company information"""
        features = {}
        
        company_name = company_data.get('company_name', '').strip()
        website = company_data.get('company_website', '').strip()
        
        # Company name features
        features['has_company_name'] = bool(company_name)
        features['company_name_length'] = len(company_name)
        
        # Generic company name indicators
        generic_names = ['company', 'inc', 'llc', 'corp', 'ltd', 'business', 'enterprise']
        features['has_generic_company_name'] = any(name in company_name.lower() for name in generic_names)
        
        # Website features
        features['has_company_website'] = bool(website)
        
        if website:
            # Check for suspicious website patterns
            suspicious_domains = ['.tk', '.ml', '.ga', '.cf', 'blogspot', 'wordpress', 'wix']
            features['has_suspicious_website'] = any(domain in website.lower() for domain in suspicious_domains)
            
            # Check if website matches company name
            if company_name:
                company_words = re.findall(r'\w+', company_name.lower())
                features['website_matches_company'] = any(word in website.lower() for word in company_words if len(word) > 3)
            else:
                features['website_matches_company'] = False
        else:
            features['has_suspicious_website'] = False
            features['website_matches_company'] = False
        
        return features
    
    def extract_job_features(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from job-specific information"""
        features = {}
        
        # Employment type features
        employment_type = job_data.get('employment_type', '').lower()
        features['is_full_time'] = employment_type == 'full_time'
        features['is_part_time'] = employment_type == 'part_time'
        features['is_contract'] = employment_type == 'contract'
        features['is_remote'] = job_data.get('remote_work', False)
        
        # Experience level features
        experience_level = job_data.get('experience_level', '').lower()
        features['requires_experience'] = experience_level in ['mid', 'senior', 'executive']
        features['entry_level'] = experience_level == 'entry'
        
        # Salary features
        salary_min = job_data.get('salary_min')
        salary_max = job_data.get('salary_max')
        
        features['has_salary_min'] = salary_min is not None
        features['has_salary_max'] = salary_max is not None
        features['has_salary_range'] = salary_min is not None and salary_max is not None
        
        if salary_min and salary_max:
            features['salary_range_width'] = float(salary_max) - float(salary_min)
            features['salary_avg'] = (float(salary_max) + float(salary_min)) / 2
            
            # Unrealistic salary checks
            features['unrealistic_high_salary'] = float(salary_min) > 200000  # Very high starting salary
            features['unrealistic_low_salary'] = float(salary_min) < 15000   # Below minimum wage annually
            features['unrealistic_range'] = (float(salary_max) - float(salary_min)) > 100000  # Very wide range
        else:
            features.update({
                'salary_range_width': 0,
                'salary_avg': 0,
                'unrealistic_high_salary': False,
                'unrealistic_low_salary': False,
                'unrealistic_range': False
            })
        
        # Application process features
        features['has_application_url'] = bool(job_data.get('application_url', '').strip())
        features['has_contact_email'] = bool(job_data.get('contact_email', '').strip())
        features['has_contact_phone'] = bool(job_data.get('contact_phone', '').strip())
        
        return features
    
    def create_feature_vector(self, job_posting_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create complete feature vector for ML models"""
        all_features = {}
        
        # Extract text features from different fields
        description_features = self.extract_text_features(job_posting_data.get('description', ''))
        requirements_features = self.extract_text_features(job_posting_data.get('requirements', ''))
        title_features = self.extract_text_features(job_posting_data.get('title', ''))
        
        # Prefix features by source
        for key, value in description_features.items():
            all_features[f'desc_{key}'] = value
        
        for key, value in requirements_features.items():
            all_features[f'req_{key}'] = value
        
        for key, value in title_features.items():
            all_features[f'title_{key}'] = value
        
        # Extract company features
        company_features = self.extract_company_features(job_posting_data)
        all_features.update(company_features)
        
        # Extract job-specific features
        job_features = self.extract_job_features(job_posting_data)
        all_features.update(job_features)
        
        # Calculate composite scores
        all_features.update(self._calculate_composite_scores(all_features))
        
        return all_features
    
    def _calculate_composite_scores(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Calculate composite fraud risk scores"""
        composite_features = {}
        
        # Overall fraud score
        fraud_indicators = [
            features.get('desc_fraud_score', 0),
            features.get('has_personal_email', False),
            features.get('has_unrealistic_salary', False),
            features.get('desc_urgency_score', 0),
            features.get('has_suspicious_website', False),
            features.get('desc_grammar_error_count', 0) > 2
        ]
        
        composite_features['overall_fraud_score'] = sum(fraud_indicators) / len(fraud_indicators)
        
        # Text quality score
        text_quality_indicators = [
            1 - features.get('desc_grammar_error_count', 0) / max(features.get('desc_word_count', 1), 1),
            1 - features.get('desc_all_caps_ratio', 0),
            features.get('desc_readability_score', 0.5),
        ]
        
        composite_features['text_quality_score'] = np.mean([max(0, min(1, score)) for score in text_quality_indicators])
        
        # Professional legitimacy score
        legitimacy_indicators = [
            features.get('has_company_website', False),
            not features.get('has_personal_email', True),
            features.get('desc_legitimate_keyword_count', 0) > 0,
            features.get('has_salary_range', False),
            not features.get('unrealistic_high_salary', True)
        ]
        
        composite_features['legitimacy_score'] = sum(legitimacy_indicators) / len(legitimacy_indicators)
        
        return composite_features


# Utility functions for data loading and preprocessing

def load_job_posting_dataset(file_path: str) -> pd.DataFrame:
    """Load job posting dataset from various formats"""
    if file_path.endswith('.csv'):
        return pd.read_csv(file_path)
    elif file_path.endswith('.json'):
        return pd.read_json(file_path)
    elif file_path.endswith('.xlsx'):
        return pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Use CSV, JSON, or Excel.")


def preprocess_dataset(df: pd.DataFrame, preprocessor: JobPostingPreprocessor) -> pd.DataFrame:
    """Preprocess entire dataset for ML training"""
    processed_data = []
    
    for index, row in df.iterrows():
        job_data = row.to_dict()
        features = preprocessor.create_feature_vector(job_data)
        
        # Add original target if available
        if 'fraudulent' in row:
            features['target'] = row['fraudulent']
        
        processed_data.append(features)
    
    return pd.DataFrame(processed_data)


def save_preprocessed_data(df: pd.DataFrame, output_path: str):
    """Save preprocessed data"""
    if output_path.endswith('.csv'):
        df.to_csv(output_path, index=False)
    elif output_path.endswith('.json'):
        df.to_json(output_path, orient='records', indent=2)
    elif output_path.endswith('.pkl'):
        df.to_pickle(output_path)
    else:
        raise ValueError("Unsupported output format. Use CSV, JSON, or PKL.")


# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = JobPostingPreprocessor()
    
    # Example job posting data
    sample_job = {
        'title': 'Data Scientist',
        'company_name': 'TechCorp Inc.',
        'description': 'We are looking for an experienced data scientist to join our team...',
        'requirements': 'Bachelor\'s degree in Computer Science, 3+ years experience...',
        'employment_type': 'full_time',
        'experience_level': 'mid',
        'salary_min': 75000,
        'salary_max': 95000,
        'company_website': 'https://techcorp.com',
        'contact_email': 'hr@techcorp.com',
        'remote_work': True
    }
    
    # Extract features
    features = preprocessor.create_feature_vector(sample_job)
    
    print("Extracted features:")
    for key, value in features.items():
        print(f"{key}: {value}")