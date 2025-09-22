# ml_models/feature_engineering.py
"""
Advanced feature engineering for fraud detection in job postings
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2, f_classif
import re
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class AdvancedFeatureEngineer:
    """
    Advanced feature engineering pipeline for job posting fraud detection
    """
    
    def __init__(self, max_features_tfidf: int = 5000, n_components_pca: int = 50):
        self.max_features_tfidf = max_features_tfidf
        self.n_components_pca = n_components_pca
        
        # Initialize transformers
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components_pca)
        self.feature_selector = None
        
        # Encoders for categorical variables
        self.label_encoders = {}
        
        # Feature importance tracking
        self.feature_importance_scores = {}
        self.selected_features = []
        
    def engineer_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer temporal features from posting dates"""
        df = df.copy()
        
        # Convert date columns
        date_columns = ['posted_date', 'deadline', 'created_at']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        if 'posted_date' in df.columns:
            # Current date for calculations
            current_date = datetime.now()
            
            # Days since posting
            df['days_since_posted'] = (current_date - df['posted_date']).dt.days
            
            # Day of week (0=Monday, 6=Sunday)
            df['posted_day_of_week'] = df['posted_date'].dt.dayofweek
            
            # Hour of day
            df['posted_hour'] = df['posted_date'].dt.hour
            
            # Month
            df['posted_month'] = df['posted_date'].dt.month
            
            # Is weekend posting (suspicious for some job types)
            df['posted_on_weekend'] = df['posted_day_of_week'].isin([5, 6])
            
            # Is posted during business hours
            df['posted_business_hours'] = df['posted_hour'].between(9, 17)
            
        if 'deadline' in df.columns and 'posted_date' in df.columns:
            # Time window for applications
            df['application_window_days'] = (df['deadline'] - df['posted_date']).dt.days
            
            # Very short application window (suspicious)
            df['short_application_window'] = df['application_window_days'] < 7
            
            # Very long application window (may indicate fake posting)
            df['long_application_window'] = df['application_window_days'] > 90
        
        return df
    
    def engineer_text_complexity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer advanced text complexity features"""
        df = df.copy()
        
        text_columns = ['description', 'requirements', 'title']
        
        for col in text_columns:
            if col in df.columns:
                prefix = col[:4]  # First 4 characters as prefix
                
                # Readability metrics
                df[f'{prefix}_flesch_reading_ease'] = df[col].apply(self._calculate_flesch_reading_ease)
                df[f'{prefix}_flesch_kincaid_grade'] = df[col].apply(self._calculate_flesch_kincaid_grade)
                
                # Lexical diversity
                df[f'{prefix}_lexical_diversity'] = df[col].apply(self._calculate_lexical_diversity)
                
                # Sentence complexity
                df[f'{prefix}_avg_words_per_sentence'] = df[col].apply(self._avg_words_per_sentence)
                df[f'{prefix}_complex_sentences_ratio'] = df[col].apply(self._complex_sentences_ratio)
                
                # Vocabulary sophistication
                df[f'{prefix}_sophisticated_words_ratio'] = df[col].apply(self._sophisticated_words_ratio)
                
                # Repetition and redundancy
                df[f'{prefix}_repetition_score'] = df[col].apply(self._calculate_repetition_score)
                
                # Information density
                df[f'{prefix}_information_density'] = df[col].apply(self._calculate_information_density)
        
        return df
    
    def engineer_company_credibility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer company credibility features"""
        df = df.copy()
        
        # Company name analysis
        if 'company_name' in df.columns:
            df['company_name_length'] = df['company_name'].str.len()
            df['company_name_word_count'] = df['company_name'].str.split().str.len()
            
            # Generic company name patterns
            generic_patterns = [
                r'\b(company|corp|inc|llc|ltd|business|enterprise|group|solutions|services)\b',
                r'\b(consulting|management|international|global|worldwide)\b',
                r'\b(tech|technology|digital|online|web|internet)\b'
            ]
            
            for i, pattern in enumerate(generic_patterns):
                df[f'company_generic_pattern_{i}'] = df['company_name'].str.contains(
                    pattern, case=False, na=False
                ).astype(int)
            
            # Number patterns in company name (suspicious)
            df['company_has_numbers'] = df['company_name'].str.contains(r'\d', na=False).astype(int)
            
            # All caps company name (unprofessional)
            df['company_all_caps'] = df['company_name'].str.isupper().astype(int)
        
        # Website analysis
        if 'company_website' in df.columns:
            df['website_length'] = df['company_website'].str.len()
            
            # Domain analysis
            df['website_domain'] = df['company_website'].str.extract(r'https?://(?:www\.)?([^/]+)')
            
            # Suspicious domain indicators
            suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.club', '.click']
            free_hosting = ['blogspot', 'wordpress', 'wix', 'weebly', 'squarespace']
            
            df['suspicious_tld'] = df['company_website'].str.contains(
                '|'.join(suspicious_tlds), case=False, na=False
            ).astype(int)
            
            df['free_hosting'] = df['company_website'].str.contains(
                '|'.join(free_hosting), case=False, na=False
            ).astype(int)
            
            # HTTPS usage (more professional)
            df['uses_https'] = df['company_website'].str.startswith('https', na=False).astype(int)
        
        return df
    
    def engineer_salary_anomaly_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer salary anomaly detection features"""
        df = df.copy()
        
        if 'salary_min' in df.columns and 'salary_max' in df.columns:
            # Salary statistics
            df['salary_range'] = df['salary_max'] - df['salary_min']
            df['salary_midpoint'] = (df['salary_min'] + df['salary_max']) / 2
            
            # Salary range analysis
            df['salary_range_ratio'] = df['salary_range'] / df['salary_min'].replace(0, np.nan)
            df['wide_salary_range'] = (df['salary_range_ratio'] > 0.5).astype(int)
            
            # Industry-specific salary analysis (simplified)
            # This would be more sophisticated with actual industry data
            tech_keywords = ['software', 'developer', 'engineer', 'data', 'analyst', 'programmer']
            finance_keywords = ['analyst', 'banker', 'finance', 'accounting', 'auditor']
            healthcare_keywords = ['nurse', 'doctor', 'medical', 'healthcare', 'clinical']
            
            if 'title' in df.columns:
                df['is_tech_role'] = df['title'].str.contains(
                    '|'.join(tech_keywords), case=False, na=False
                ).astype(int)
                df['is_finance_role'] = df['title'].str.contains(
                    '|'.join(finance_keywords), case=False, na=False
                ).astype(int)
                df['is_healthcare_role'] = df['title'].str.contains(
                    '|'.join(healthcare_keywords), case=False, na=False
                ).astype(int)
                
                # Salary expectations by role type
                df['salary_vs_role_expectation'] = 0  # Placeholder for complex logic
        
        # Unrealistic salary patterns
        if 'salary_min' in df.columns:
            # Minimum wage considerations (simplified to $15/hour = $31,200/year)
            df['below_minimum_wage'] = (df['salary_min'] < 31200).astype(int)
            
            # Extremely high salaries for entry-level positions
            if 'experience_level' in df.columns:
                df['high_salary_entry_level'] = (
                    (df['experience_level'] == 'entry') & 
                    (df['salary_min'] > 80000)
                ).astype(int)
        
        return df
    
    def engineer_contact_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer contact pattern features"""
        df = df.copy()
        
        # Email analysis
        if 'contact_email' in df.columns:
            # Extract email domain
            df['email_domain'] = df['contact_email'].str.extract(r'@(.+)')
            
            # Personal email domains
            personal_domains = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'aol.com']
            df['personal_email_domain'] = df['email_domain'].isin(personal_domains).astype(int)
            
            # Professional email patterns
            df['email_matches_company'] = 0  # Placeholder for complex matching logic
            
            # Email complexity
            df['email_local_length'] = df['contact_email'].str.extract(r'([^@]+)@').str.len()
            df['email_has_numbers'] = df['contact_email'].str.contains(r'\d', na=False).astype(int)
        
        # Phone analysis
        if 'contact_phone' in df.columns:
            # Phone number patterns
            df['phone_length'] = df['contact_phone'].str.len()
            
            # Common fake phone patterns
            fake_patterns = ['555-0100', '555-0101', '555-0199', '123-456-7890', '000-000-0000']
            df['fake_phone_pattern'] = df['contact_phone'].isin(fake_patterns).astype(int)
            
            # Repetitive digit patterns
            df['phone_repetitive_digits'] = df['contact_phone'].apply(self._has_repetitive_digits)
        
        return df
    
    def create_tfidf_features(self, df: pd.DataFrame, text_column: str, 
                             fit: bool = True) -> pd.DataFrame:
        """Create TF-IDF features from text column"""
        if text_column not in df.columns:
            return df
        
        # Clean and prepare text
        texts = df[text_column].fillna('').astype(str)
        
        if fit:
            # Initialize and fit TF-IDF vectorizer
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.max_features_tfidf,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                lowercase=True,
                strip_accents='unicode'
            )
            
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted. Set fit=True first.")
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)
        
        # Convert to DataFrame
        feature_names = [f'tfidf_{text_column}_{i}' for i in range(tfidf_matrix.shape[1])]
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=feature_names,
            index=df.index
        )
        
        return pd.concat([df, tfidf_df], axis=1)
    
    def create_word_embedding_features(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Create word embedding features (simplified version)"""
        if text_column not in df.columns:
            return df
        
        # This is a simplified version - in production, you'd use actual word embeddings
        # like Word2Vec, GloVe, or transformer-based embeddings
        
        texts = df[text_column].fillna('').astype(str)
        
        # Create simple statistical features as proxies for embeddings
        embedding_features = pd.DataFrame(index=df.index)
        
        # Average word length
        embedding_features[f'{text_column}_avg_word_len'] = texts.apply(
            lambda x: np.mean([len(word) for word in x.split()]) if x.split() else 0
        )
        
        # Vocabulary richness
        embedding_features[f'{text_column}_vocab_richness'] = texts.apply(
            lambda x: len(set(x.split())) / len(x.split()) if x.split() else 0
        )
        
        # Sentence structure complexity
        embedding_features[f'{text_column}_sentence_complexity'] = texts.apply(
            lambda x: len([s for s in x.split('.') if ',' in s]) / max(len(x.split('.')), 1)
        )
        
        return pd.concat([df, embedding_features], axis=1)
    
    def engineer_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between different variables"""
        df = df.copy()
        
        # Salary and experience interaction
        if all(col in df.columns for col in ['salary_min', 'experience_level']):
            # Create dummy variables for experience level
            exp_levels = ['entry', 'mid', 'senior', 'executive']
            for level in exp_levels:
                if f'exp_{level}' not in df.columns:
                    df[f'exp_{level}'] = (df['experience_level'] == level).astype(int)
                
                # Salary-experience interactions
                df[f'salary_min_x_exp_{level}'] = df['salary_min'] * df[f'exp_{level}']
        
        # Company and salary interaction
        if all(col in df.columns for col in ['company_name_length', 'salary_min']):
            df['company_name_salary_interaction'] = df['company_name_length'] * df['salary_min'] / 1000
        
        # Text length and fraud score interaction
        text_cols = [col for col in df.columns if 'word_count' in col]
        fraud_cols = [col for col in df.columns if 'fraud_score' in col]
        
        for text_col in text_cols:
            for fraud_col in fraud_cols:
                interaction_name = f'{text_col}_x_{fraud_col}'
                df[interaction_name] = df[text_col] * df[fraud_col]
        
        return df
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, 
                       method: str = 'chi2', k: int = 100) -> pd.DataFrame:
        """Select best features using statistical tests"""
        # Handle missing values
        X_filled = X.fillna(0)
        
        # Select features
        if method == 'chi2':
            # Ensure non-negative values for chi2
            X_positive = X_filled - X_filled.min() + 1e-10
            selector = SelectKBest(score_func=chi2, k=min(k, X_positive.shape[1]))
        else:
            selector = SelectKBest(score_func=f_classif, k=min(k, X_filled.shape[1]))
        
        X_selected = selector.fit_transform(X_filled, y)
        
        # Get selected feature names
        selected_features = X.columns[selector.get_support()].tolist()
        self.selected_features = selected_features
        
        # Store feature scores
        feature_scores = selector.scores_
        self.feature_importance_scores = dict(zip(X.columns, feature_scores))
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale features using StandardScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X.fillna(0))
        else:
            X_scaled = self.scaler.transform(X.fillna(0))
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def apply_pca(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Apply PCA for dimensionality reduction"""
        if fit:
            X_pca = self.pca.fit_transform(X.fillna(0))
        else:
            X_pca = self.pca.transform(X.fillna(0))
        
        pca_columns = [f'pca_component_{i}' for i in range(X_pca.shape[1])]
        return pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
    
    # Helper methods for complex calculations
    
    def _calculate_flesch_reading_ease(self, text: str) -> float:
        """Calculate Flesch Reading Ease score"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        # Simplified calculation
        sentences = len(re.split(r'[.!?]+', text))
        words = len(text.split())
        syllables = sum(self._count_syllables(word) for word in text.split())
        
        if sentences == 0 or words == 0:
            return 0
        
        score = 206.835 - (1.015 * words / sentences) - (84.6 * syllables / words)
        return max(0, min(100, score))
    
    def _calculate_flesch_kincaid_grade(self, text: str) -> float:
        """Calculate Flesch-Kincaid Grade Level"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        sentences = len(re.split(r'[.!?]+', text))
        words = len(text.split())
        syllables = sum(self._count_syllables(word) for word in text.split())
        
        if sentences == 0 or words == 0:
            return 0
        
        grade = (0.39 * words / sentences) + (11.8 * syllables / words) - 15.59
        return max(0, grade)
    
    def _count_syllables(self, word: str) -> int:
        """Count syllables in a word (simplified)"""
        word = word.lower()
        syllables = 0
        previous_was_vowel = False
        
        for char in word:
            is_vowel = char in 'aeiouy'
            if is_vowel and not previous_was_vowel:
                syllables += 1
            previous_was_vowel = is_vowel
        
        # Handle silent e
        if word.endswith('e'):
            syllables -= 1
        
        return max(1, syllables)
    
    def _calculate_lexical_diversity(self, text: str) -> float:
        """Calculate lexical diversity (Type-Token Ratio)"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        words = text.lower().split()
        if not words:
            return 0
        
        unique_words = set(words)
        return len(unique_words) / len(words)
    
    def _avg_words_per_sentence(self, text: str) -> float:
        """Calculate average words per sentence"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0
        
        total_words = sum(len(sentence.split()) for sentence in sentences)
        return total_words / len(sentences)
    
    def _complex_sentences_ratio(self, text: str) -> float:
        """Calculate ratio of complex sentences (with commas, conjunctions)"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0
        
        complex_indicators = [',', 'and', 'but', 'or', 'however', 'therefore', 'because']
        complex_sentences = sum(
            1 for sentence in sentences 
            if any(indicator in sentence.lower() for indicator in complex_indicators)
        )
        
        return complex_sentences / len(sentences)
    
    def _sophisticated_words_ratio(self, text: str) -> float:
        """Calculate ratio of sophisticated words (3+ syllables)"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        words = text.split()
        if not words:
            return 0
        
        sophisticated_words = sum(1 for word in words if self._count_syllables(word) >= 3)
        return sophisticated_words / len(words)
    
    def _calculate_repetition_score(self, text: str) -> float:
        """Calculate repetition score"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        words = text.lower().split()
        if len(words) < 2:
            return 0
        
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        repeated_words = sum(count - 1 for count in word_counts.values() if count > 1)
        return repeated_words / len(words)
    
    def _calculate_information_density(self, text: str) -> float:
        """Calculate information density (content words / total words)"""
        if not isinstance(text, str) or not text.strip():
            return 0
        
        words = text.lower().split()
        if not words:
            return 0
        
        # Simple list of function words (articles, prepositions, etc.)
        function_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'must', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him',
            'her', 'us', 'them', 'my', 'your', 'his', 'its', 'our', 'their'
        }
        
        content_words = sum(1 for word in words if word not in function_words)
        return content_words / len(words)
    
    def _has_repetitive_digits(self, phone: str) -> int:
        """Check if phone number has repetitive digit patterns"""
        if not isinstance(phone, str):
            return 0
        
        # Remove non-digits
        digits = re.sub(r'\D', '', phone)
        
        # Check for patterns like 1111, 2222, etc.
        for digit in '0123456789':
            if digit * 3 in digits:
                return 1
        
        return 0


# Example usage and testing
if __name__ == "__main__":
    # Create sample data
    sample_data = {
        'title': ['Data Scientist', 'Make Money Fast!!!', 'Senior Developer'],
        'description': [
            'We are seeking an experienced data scientist with strong analytical skills...',
            'URGENT!!! Make $5000 per week working from home! No experience needed! Contact now!',
            'Join our development team to build innovative software solutions...'
        ],
        'company_name': ['TechCorp Inc.', 'QuickCash LLC', 'Software Solutions Ltd.'],
        'salary_min': [75000, 500000, 85000],
        'salary_max': [95000, 600000, 105000],
        'contact_email': ['hr@techcorp.com', 'contact@gmail.com', 'careers@softsol.com'],
        'fraudulent': [0, 1, 0]  # Target variable
    }
    
    df = pd.DataFrame(sample_data)
    
    # Initialize feature engineer
    engineer = AdvancedFeatureEngineer()
    
    # Apply various feature engineering steps
    df = engineer.engineer_temporal_features(df)
    df = engineer.engineer_text_complexity_features(df)
    df = engineer.engineer_company_credibility_features(df)
    df = engineer.engineer_salary_anomaly_features(df)
    df = engineer.engineer_contact_pattern_features(df)
    df = engineer.engineer_interaction_features(df)
    
    print("Engineered features:")
    print(df.columns.tolist())
    print(f"Total features: {len(df.columns)}")
    
    # Feature selection example
    X = df.select_dtypes(include=[np.number]).drop('fraudulent', axis=1, errors='ignore')
    y = df['fraudulent']
    
    if len(X.columns) > 0:
        X_selected = engineer.select_features(X, y, k=10)
        print(f"Selected features: {X_selected.columns.tolist()}")
        print(f"Feature importance scores: {engineer.feature_importance_scores}")