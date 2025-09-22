#!/usr/bin/env python
"""
Enhanced ML Training System with Data Augmentation
==================================================

This system uses the existing dataset and generates additional training data
to improve model accuracy through better feature engineering and larger dataset.
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import joblib


class EnhancedFraudTrainer:
    """Enhanced ML trainer with data augmentation and better feature engineering"""
    
    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.scaler = None
        self.feature_names = []
        self.best_model = None
        
    def load_and_augment_data(self):
        """Load existing data and generate additional training samples"""
        
        print("📊 Loading and augmenting dataset...")
        
        # Load original dataset
        try:
            df_original = pd.read_csv("ml_models/datasets/job_fraud_dataset_20250922_130011.csv", encoding='utf-8')
            print(f"Original dataset: {len(df_original)} samples")
        except:
            print("Could not load original dataset, creating from scratch")
            df_original = pd.DataFrame()
        
        # Generate comprehensive training dataset
        df_augmented = self.generate_comprehensive_dataset(1000)
        
        # Combine with original if available
        if not df_original.empty:
            # Ensure column compatibility
            common_columns = ['title', 'description', 'company_name', 'location', 
                            'salary_min', 'salary_max', 'is_fraudulent']
            
            df_original_subset = df_original[common_columns] if all(col in df_original.columns for col in common_columns) else pd.DataFrame()
            
            if not df_original_subset.empty:
                df_combined = pd.concat([df_original_subset, df_augmented[common_columns]], ignore_index=True)
            else:
                df_combined = df_augmented
        else:
            df_combined = df_augmented
        
        print(f"Combined dataset: {len(df_combined)} samples")
        print(f"Fraud distribution: {df_combined['is_fraudulent'].value_counts().to_dict()}")
        print(f"Fraud rate: {df_combined['is_fraudulent'].mean():.1%}")
        
        return df_combined
    
    def generate_comprehensive_dataset(self, n_samples=1000):
        """Generate a comprehensive dataset with realistic job postings"""
        
        print("🔧 Generating comprehensive training dataset...")
        
        # Legitimate job templates
        legitimate_jobs = [
            {
                'title': 'Senior Software Engineer',
                'description': 'We are seeking an experienced software engineer to join our team. You will develop scalable web applications using modern technologies and collaborate with cross-functional teams.',
                'company_name': 'TechCorp Inc',
                'location': 'San Francisco, CA',
                'salary_min': 120000,
                'salary_max': 160000,
                'is_fraudulent': 0
            },
            {
                'title': 'Data Scientist',
                'description': 'Looking for a data scientist to analyze large datasets, build predictive models, and provide insights to drive business decisions.',
                'company_name': 'DataTech Solutions',
                'location': 'New York, NY',
                'salary_min': 100000,
                'salary_max': 140000,
                'is_fraudulent': 0
            },
            {
                'title': 'Marketing Manager',
                'description': 'Lead marketing campaigns, develop brand strategy, and manage social media presence for our growing company.',
                'company_name': 'Marketing Pro',
                'location': 'Chicago, IL',
                'salary_min': 70000,
                'salary_max': 95000,
                'is_fraudulent': 0
            },
            {
                'title': 'Project Manager',
                'description': 'Manage software development projects from conception to delivery. Coordinate with development teams and stakeholders.',
                'company_name': 'Project Solutions LLC',
                'location': 'Austin, TX',
                'salary_min': 85000,
                'salary_max': 110000,
                'is_fraudulent': 0
            },
            {
                'title': 'UX Designer',
                'description': 'Design user interfaces and experiences for web and mobile applications. Work closely with product and engineering teams.',
                'company_name': 'Design Studio',
                'location': 'Seattle, WA',
                'salary_min': 75000,
                'salary_max': 100000,
                'is_fraudulent': 0
            },
            {
                'title': 'Sales Representative',
                'description': 'Build relationships with clients, identify new business opportunities, and achieve sales targets in the B2B software market.',
                'company_name': 'SalesForce Pro',
                'location': 'Boston, MA',
                'salary_min': 60000,
                'salary_max': 80000,
                'is_fraudulent': 0
            }
        ]
        
        # Fraudulent job templates
        fraudulent_jobs = [
            {
                'title': 'URGENT!!! Work From Home - Make $5000/Week!!!',
                'description': 'AMAZING OPPORTUNITY!!! Make HUGE money working from home! NO EXPERIENCE needed! Just 2 hours per day! GUARANTEED $5000 per week! Send $50 processing fee to get started!',
                'company_name': 'QuickCash LLC',
                'location': 'Remote',
                'salary_min': 260000,
                'salary_max': 260000,
                'is_fraudulent': 1
            },
            {
                'title': 'Easy Money!!! $100/hour GUARANTEED!!!',
                'description': 'Work just 2 hours daily! GUARANTEED $100 per hour! No skills required! Wire $100 activation fee to start immediately! UNLIMITED earning potential!',
                'company_name': 'Fast Money Co',
                'location': 'Anywhere',
                'salary_min': 200000,
                'salary_max': 200000,
                'is_fraudulent': 1
            },
            {
                'title': 'FREE Laptop + $3000 Weekly Income!!!',
                'description': 'Get FREE laptop and earn $3000 weekly! Simple data entry work! Send SSN and bank account details for verification! Act NOW - limited spots!',
                'company_name': 'Home Workers United',
                'location': 'Remote',
                'salary_min': 156000,
                'salary_max': 156000,
                'is_fraudulent': 1
            },
            {
                'title': 'Mystery Shopper - Earn $300/day!!!',
                'description': 'Become a mystery shopper! Earn $300 daily! Cash advance available! Wire $200 for supplies and keep the rest! Easy work!',
                'company_name': 'Mystery Shop Pro',
                'location': 'Your City',
                'salary_min': 109500,
                'salary_max': 109500,
                'is_fraudulent': 1
            },
            {
                'title': 'IMMEDIATE START!!! Package Forwarding $4000/month',
                'description': 'Forward packages from your home! Earn $4000 monthly! No experience needed! Just provide address and receive packages! Wire $150 registration fee!',
                'company_name': 'Package Solutions',
                'location': 'Home Based',
                'salary_min': 48000,
                'salary_max': 48000,
                'is_fraudulent': 1
            },
            {
                'title': 'Online Survey Taker - $75/hour!!!',
                'description': 'Take online surveys and earn $75/hour! Work from anywhere! No commitment! Pay $25 membership fee to access exclusive high-paying surveys!',
                'company_name': 'Survey Money',
                'location': 'Online',
                'salary_min': 156000,
                'salary_max': 156000,
                'is_fraudulent': 1
            }
        ]
        
        # Generate dataset
        data = []
        fraud_rate = 0.3  # 30% fraudulent jobs
        
        for i in range(n_samples):
            if np.random.random() < fraud_rate:
                # Generate fraudulent job
                base_job = np.random.choice(fraudulent_jobs).copy()
                job = self._add_variation_fraudulent(base_job, i)
            else:
                # Generate legitimate job
                base_job = np.random.choice(legitimate_jobs).copy()
                job = self._add_variation_legitimate(base_job, i)
            
            job['id'] = i + 1
            data.append(job)
        
        df = pd.DataFrame(data)
        print(f"Generated {len(df)} job postings ({df['is_fraudulent'].sum()} fraudulent)")
        
        return df
    
    def _add_variation_fraudulent(self, job, index):
        """Add variation to fraudulent job postings"""
        
        # Salary variations (keep unrealistic)
        base_salary = job['salary_min']
        variation = np.random.uniform(0.8, 1.5)
        job['salary_min'] = int(base_salary * variation)
        job['salary_max'] = job['salary_min']
        
        # Title variations
        urgent_words = ['URGENT!!!', 'IMMEDIATE!!!', 'ACT NOW!!!', 'LIMITED TIME!!!']
        money_words = ['Easy Money', 'Quick Cash', 'Fast Money', 'Big Bucks']
        
        if np.random.random() < 0.7:
            job['title'] = np.random.choice(urgent_words) + ' ' + job['title']
        
        # Description variations
        scam_phrases = [
            'No experience needed!', 'GUARANTEED income!', 'Work from home!',
            'Send processing fee!', 'Wire money now!', 'Act FAST!',
            'Limited spots available!', 'FREE training provided!',
            'Earn while you sleep!', 'No boss to answer to!'
        ]
        
        # Add random scam phrases
        num_phrases = np.random.randint(1, 4)
        additional_phrases = np.random.choice(scam_phrases, num_phrases, replace=False)
        job['description'] += ' ' + ' '.join(additional_phrases)
        
        # Company name variations
        scam_companies = ['QuickCash', 'FastMoney', 'EasyWork', 'HomeProfit', 'WorkFree']
        if np.random.random() < 0.5:
            job['company_name'] = np.random.choice(scam_companies) + ' ' + np.random.choice(['LLC', 'Inc', 'Co', 'Group'])
        
        return job
    
    def _add_variation_legitimate(self, job, index):
        """Add variation to legitimate job postings"""
        
        # Salary variations (realistic)
        base_min = job['salary_min']
        base_max = job['salary_max']
        variation = np.random.uniform(0.9, 1.1)
        
        job['salary_min'] = int(base_min * variation)
        job['salary_max'] = int(base_max * variation)
        
        # Ensure salary_max > salary_min
        if job['salary_max'] <= job['salary_min']:
            job['salary_max'] = job['salary_min'] + np.random.randint(10000, 30000)
        
        # Add realistic job requirements
        requirements = [
            'Bachelor degree required', '3+ years experience', 'Strong communication skills',
            'Team player', 'Problem-solving abilities', 'Attention to detail',
            'Proficiency in relevant software', 'Industry certification preferred'
        ]
        
        # Add 1-3 requirements
        num_reqs = np.random.randint(1, 4)
        selected_reqs = np.random.choice(requirements, num_reqs, replace=False)
        job['description'] += ' Requirements: ' + ', '.join(selected_reqs) + '.'
        
        # Company variations
        company_suffixes = ['Inc', 'LLC', 'Corp', 'Solutions', 'Technologies', 'Group']
        if np.random.random() < 0.3:
            base_name = job['company_name'].split()[0]
            job['company_name'] = base_name + ' ' + np.random.choice(company_suffixes)
        
        # Location variations
        cities = ['San Francisco, CA', 'New York, NY', 'Chicago, IL', 'Austin, TX', 
                 'Seattle, WA', 'Boston, MA', 'Denver, CO', 'Atlanta, GA']
        if np.random.random() < 0.4:
            job['location'] = np.random.choice(cities)
        
        return job
    
    def extract_enhanced_features(self, df):
        """Extract enhanced features for better ML performance"""
        
        print("🔧 Extracting enhanced features...")
        
        # Combine text fields
        df['combined_text'] = (
            df['title'].fillna('') + ' ' + 
            df['description'].fillna('')
        )
        
        # TF-IDF Features
        self.vectorizer = TfidfVectorizer(
            max_features=800,
            stop_words='english',
            ngram_range=(1, 3),
            lowercase=True,
            min_df=2,
            max_df=0.9
        )
        
        text_features = self.vectorizer.fit_transform(df['combined_text']).toarray()
        print(f"Text features: {text_features.shape[1]}")
        
        # Enhanced numerical features
        numerical_features = []
        
        for _, row in df.iterrows():
            features = self._extract_numerical_features_enhanced(row)
            numerical_features.append(features)
        
        numerical_features = np.array(numerical_features)
        
        # Scale numerical features
        self.scaler = StandardScaler()
        numerical_features_scaled = self.scaler.fit_transform(numerical_features)
        
        print(f"Numerical features: {numerical_features_scaled.shape[1]}")
        
        # Combine features
        X = np.hstack([text_features, numerical_features_scaled])
        y = df['is_fraudulent'].values
        
        print(f"Total features: {X.shape[1]}")
        return X, y
    
    def _extract_numerical_features_enhanced(self, row):
        """Extract comprehensive numerical features"""
        
        title = str(row['title'])
        description = str(row['description'])
        company = str(row['company_name'])
        location = str(row['location'])
        
        # Salary features
        salary_min = float(row['salary_min']) if pd.notna(row['salary_min']) else 0
        salary_max = float(row['salary_max']) if pd.notna(row['salary_max']) else 0
        salary_range = salary_max - salary_min
        
        features = [
            # Basic salary features
            salary_min,
            salary_max,
            salary_range,
            
            # Text length features
            len(title),
            len(description),
            len(company),
            len(location),
            
            # Word count features
            len(title.split()),
            len(description.split()),
            
            # Punctuation analysis
            title.count('!'),
            title.count('?'),
            title.count('$'),
            description.count('!'),
            description.count('?'),
            description.count('$'),
            
            # Capitalization analysis
            len(re.findall(r'[A-Z]{2,}', title)),  # ALL CAPS words in title
            len(re.findall(r'[A-Z]{3,}', description)),  # ALL CAPS words in description
            sum(1 for c in title if c.isupper()) / max(len(title), 1),  # Caps ratio in title
            
            # Suspicious pattern detection
            1 if re.search(r'\$\d+.*week', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*hour', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*day', title + description, re.I) else 0,
            1 if re.search(r'\$\d+.*month', title + description, re.I) else 0,
            
            # Fraud keyword detection
            1 if 'work from home' in (title + description).lower() else 0,
            1 if 'no experience' in (title + description).lower() else 0,
            1 if 'guaranteed' in (title + description).lower() else 0,
            1 if 'urgent' in (title + description).lower() else 0,
            1 if 'limited time' in (title + description).lower() else 0,
            1 if 'act now' in (title + description).lower() else 0,
            1 if 'amazing opportunity' in (title + description).lower() else 0,
            1 if 'easy money' in (title + description).lower() else 0,
            1 if 'processing fee' in (title + description).lower() else 0,
            1 if 'wire money' in (title + description).lower() else 0,
            1 if 'send money' in (title + description).lower() else 0,
            1 if 'activation fee' in (title + description).lower() else 0,
            
            # Salary reasonableness (unrealistic high salaries are suspicious)
            1 if salary_min > 200000 else 0,
            1 if salary_max > 300000 else 0,
            1 if salary_range == 0 and salary_min > 0 else 0,  # Exact salary (suspicious)
            
            # Company analysis
            1 if 'llc' in company.lower() and len(company.split()) <= 2 else 0,
            1 if any(word in company.lower() for word in ['quick', 'fast', 'easy', 'money']) else 0,
            
            # Location analysis
            1 if location.lower() in ['remote', 'anywhere', 'home', 'online'] else 0,
        ]
        
        return features
    
    def train_optimized_models(self, X, y):
        """Train optimized ML models"""
        
        print("🎯 Training optimized ML models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Define optimized models
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=42
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                random_state=42
            ),
            'svm': SVC(
                C=10,
                kernel='rbf',
                gamma='scale',
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                C=1,
                penalty='l2',
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            )
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n   🔄 Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            f1 = f1_score(y_test, y_pred)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
            
            self.models[name] = model
            results[name] = {
                'f1': f1,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"      F1: {f1:.3f}, Accuracy: {accuracy:.3f}")
            print(f"      CV F1: {cv_scores.mean():.3f}±{cv_scores.std():.3f}")
        
        # Find best model
        best_f1 = max(results.values(), key=lambda x: x['f1'])['f1']
        self.best_model = max(results.keys(), key=lambda k: results[k]['f1'])
        
        print(f"\n✅ Best model: {self.best_model} (F1: {best_f1:.3f})")
        
        return results, X_test, y_test
    
    def save_trained_models(self):
        """Save all trained models"""
        
        print("\n💾 Saving trained models...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save models
        for name, model in self.models.items():
            filename = f"ml_models/trained_models/enhanced_{name}_{timestamp}.joblib"
            joblib.dump(model, filename)
            print(f"   Saved {name}: {filename}")
        
        # Save preprocessing components
        preprocessing = {
            'vectorizer': self.vectorizer,
            'scaler': self.scaler,
            'best_model': self.best_model,
            'timestamp': timestamp
        }
        
        preprocessing_file = f"ml_models/trained_models/enhanced_preprocessing_{timestamp}.joblib"
        joblib.dump(preprocessing, preprocessing_file)
        print(f"   Saved preprocessing: {preprocessing_file}")
        
        return timestamp
    
    def test_real_time_prediction(self):
        """Test the trained models with real-time predictions"""
        
        print("\n⚡ Testing real-time predictions...")
        
        test_jobs = [
            {
                'title': 'Senior Python Developer',
                'description': 'Join our team to develop scalable web applications using Python and Django. Requirements: 5+ years experience, Bachelor degree.',
                'company_name': 'TechCorp Inc',
                'location': 'San Francisco, CA',
                'salary_min': 120000,
                'salary_max': 160000
            },
            {
                'title': 'URGENT!!! Work From Home - Make $5000/Week!!!',
                'description': 'AMAZING opportunity! NO EXPERIENCE needed! GUARANTEED $5000 weekly! Send $50 processing fee to start immediately!',
                'company_name': 'QuickCash LLC',
                'location': 'Remote',
                'salary_min': 260000,
                'salary_max': 260000
            }
        ]
        
        for i, job in enumerate(test_jobs, 1):
            print(f"\n   Test Case {i}: {job['title'][:40]}...")
            
            # Create DataFrame for feature extraction
            job_df = pd.DataFrame([job])
            
            # Extract features (without fitting)
            job_df['combined_text'] = job_df['title'] + ' ' + job_df['description']
            text_features = self.vectorizer.transform(job_df['combined_text']).toarray()
            
            numerical_features = []
            for _, row in job_df.iterrows():
                features = self._extract_numerical_features_enhanced(row)
                numerical_features.append(features)
            
            numerical_features = np.array(numerical_features)
            numerical_features_scaled = self.scaler.transform(numerical_features)
            
            X_job = np.hstack([text_features, numerical_features_scaled])
            
            # Get prediction from best model
            model = self.models[self.best_model]
            prediction = model.predict(X_job)[0]
            probability = model.predict_proba(X_job)[0][1]
            
            print(f"      Prediction: {'FRAUDULENT' if prediction else 'LEGITIMATE'}")
            print(f"      Fraud Probability: {probability:.1%}")
            print(f"      Confidence: {max(probability, 1-probability):.1%}")
    
    def generate_performance_report(self, results, X_test, y_test):
        """Generate comprehensive performance report"""
        
        print("\n" + "="*60)
        print("ENHANCED ML TRAINING RESULTS")
        print("="*60)
        
        print(f"\nDataset Statistics:")
        print(f"  Total samples: {len(X_test) * 5}")  # Approximate (80% train)
        print(f"  Test samples: {len(X_test)}")
        print(f"  Features: {X_test.shape[1]}")
        print(f"  Fraud rate: {y_test.mean():.1%}")
        
        print(f"\nModel Performance Comparison:")
        print("-" * 40)
        
        for model_name, metrics in results.items():
            print(f"{model_name.upper()}:")
            print(f"  F1 Score:     {metrics['f1']:.3f}")
            print(f"  Accuracy:     {metrics['accuracy']:.3f}")
            print(f"  CV F1:        {metrics['cv_mean']:.3f}±{metrics['cv_std']:.3f}")
            print()
        
        # Detailed report for best model
        print(f"Best Model Details ({self.best_model}):")
        print("-" * 35)
        
        best_model_obj = self.models[self.best_model]
        y_pred = best_model_obj.predict(X_test)
        
        print(classification_report(y_test, y_pred, 
                                  target_names=['Legitimate', 'Fraudulent']))
        
        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"  True Negatives:  {cm[0,0]:3d}  |  False Positives: {cm[0,1]:3d}")
        print(f"  False Negatives: {cm[1,0]:3d}  |  True Positives:  {cm[1,1]:3d}")


def main():
    """Main training function"""
    
    print("🚀 Enhanced ML Training for JobGuard Pro")
    print("=" * 45)
    
    # Initialize trainer
    trainer = EnhancedFraudTrainer()
    
    # Load and augment data
    df = trainer.load_and_augment_data()
    
    # Extract features
    X, y = trainer.extract_enhanced_features(df)
    
    # Train models
    results, X_test, y_test = trainer.train_optimized_models(X, y)
    
    # Save models
    timestamp = trainer.save_trained_models()
    
    # Test predictions
    trainer.test_real_time_prediction()
    
    # Generate report
    trainer.generate_performance_report(results, X_test, y_test)
    
    print(f"\n🎉 Enhanced training completed successfully!")
    print(f"Models saved with timestamp: {timestamp}")
    print(f"Best performing model: {trainer.best_model}")
    
    return trainer, results


if __name__ == '__main__':
    trainer, results = main()