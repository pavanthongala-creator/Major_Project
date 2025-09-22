# ml_models/train_models.py
"""
Standalone script for training ML models for fraud detection
"""
import os
import sys
import django
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from ml_models.models import JobPosting, MLModel, FraudPrediction
from ml_models.preprocessing import JobPostingPreprocessor
from ml_models.feature_engineering import AdvancedFeatureEngineer
from ml_models.ml_algorithms import MLModelManager


class ModelTrainer:
    """
    Complete model training pipeline for JobGuard Pro
    """
    
    def __init__(self):
        self.preprocessor = JobPostingPreprocessor()
        self.feature_engineer = AdvancedFeatureEngineer()
        self.model_manager = MLModelManager()
        
        print("JobGuard Pro Model Trainer initialized")
        print("=" * 60)
    
    def load_training_data(self):
        """Load training data from database or create synthetic data"""
        try:
            # Try to load from database
            job_postings = JobPosting.objects.filter(fraudprediction__isnull=False)
            
            if job_postings.count() >= 100:
                print(f"Loading {job_postings.count()} labeled job postings from database...")
                
                training_data = []
                for job in job_postings:
                    try:
                        prediction = job.fraudprediction
                        training_data.append({
                            'title': job.title,
                            'description': job.description,
                            'requirements': job.requirements or '',
                            'company_name': job.company_name,
                            'company_website': job.company_website or '',
                            'salary_min': job.salary_min or 0,
                            'salary_max': job.salary_max or 0,
                            'location': job.location or '',
                            'employment_type': job.employment_type or '',
                            'experience_level': job.experience_level or '',
                            'contact_email': job.contact_email or '',
                            'contact_phone': job.contact_phone or '',
                            'fraudulent': 1 if prediction.is_fraudulent else 0
                        })
                    except Exception as e:
                        print(f"Skipping job {job.id}: {e}")
                        continue
                
                if len(training_data) >= 50:
                    return pd.DataFrame(training_data)
            
            # If insufficient data, create synthetic dataset
            print("Insufficient database data. Creating synthetic training dataset...")
            return self.create_synthetic_data()
            
        except Exception as e:
            print(f"Error loading database data: {e}")
            print("Creating synthetic training dataset...")
            return self.create_synthetic_data()
    
    def create_synthetic_data(self, n_samples=2000):
        """Create synthetic training data for model development"""
        print(f"Generating {n_samples} synthetic job postings...")
        
        np.random.seed(42)
        
        # Job titles (legitimate vs fraudulent patterns)
        legitimate_titles = [
            "Software Engineer", "Data Analyst", "Marketing Manager", "Sales Representative",
            "Product Manager", "UX Designer", "Accountant", "HR Specialist", 
            "Customer Service Representative", "Project Manager", "Business Analyst",
            "Frontend Developer", "Backend Developer", "DevOps Engineer", "QA Tester"
        ]
        
        fraudulent_titles = [
            "MAKE $5000 WEEKLY!!!", "Work From Home - Easy Money!", "Data Entry - No Experience!",
            "Mystery Shopper Needed!", "Envelope Stuffing Job", "Get Rich Quick Opportunity",
            "Online Survey Taker", "Easy Cash Now!", "Part-time Work $$$", "Home Assembly Work"
        ]
        
        # Company names
        legitimate_companies = [
            "TechCorp Solutions", "Innovative Systems Inc.", "Global Dynamics Ltd.",
            "DataStream Analytics", "CloudFirst Technologies", "NextGen Software",
            "Precision Marketing", "Strategic Consulting Group", "Digital Innovations",
            "Enterprise Solutions LLC", "Modern Technologies", "Advanced Systems Corp."
        ]
        
        fraudulent_companies = [
            "QuickCash Inc.", "EasyMoney LLC", "FastPay Solutions", "InstantWealth Corp.",
            "HomeCash Ltd.", "MoneyMaker Inc.", "CashFlow Company", "RichQuick LLC",
            "EarnFast Corp.", "MoneyTree Solutions", "CashMaster Inc.", "WealthBuilder LLC"
        ]
        
        # Generate data
        data = []
        
        for i in range(n_samples):
            # Determine if fraudulent (30% fraudulent, 70% legitimate)
            is_fraudulent = np.random.choice([0, 1], p=[0.7, 0.3])
            
            if is_fraudulent:
                title = np.random.choice(fraudulent_titles)
                company = np.random.choice(fraudulent_companies)
                
                # Fraudulent job characteristics
                description = self._generate_fraudulent_description()
                salary_min = np.random.choice([0, np.random.randint(80000, 200000)])  # Often too high or missing
                salary_max = salary_min + np.random.randint(10000, 50000) if salary_min > 0 else 0
                contact_email = f"contact@gmail.com"  # Personal email
                contact_phone = np.random.choice(["555-0100", "123-456-7890", ""])
                requirements = np.random.choice(["", "No experience needed!", "Must be 18+"])
                
            else:
                title = np.random.choice(legitimate_titles)
                company = np.random.choice(legitimate_companies)
                
                # Legitimate job characteristics
                description = self._generate_legitimate_description(title)
                salary_min = np.random.randint(40000, 120000)
                salary_max = salary_min + np.random.randint(10000, 30000)
                company_domain = company.lower().replace(' ', '').replace('.', '').replace(',', '')
                contact_email = f"hr@{company_domain}.com"
                contact_phone = f"{np.random.randint(100, 999)}-{np.random.randint(100, 999)}-{np.random.randint(1000, 9999)}"
                requirements = self._generate_requirements(title)
            
            data.append({
                'title': title,
                'description': description,
                'requirements': requirements,
                'company_name': company,
                'company_website': f"https://{company.lower().replace(' ', '').replace('.', '').replace(',', '')}.com" if not is_fraudulent else "",
                'salary_min': salary_min,
                'salary_max': salary_max,
                'location': np.random.choice(["New York, NY", "San Francisco, CA", "Chicago, IL", "Remote", "Austin, TX"]),
                'employment_type': np.random.choice(["full-time", "part-time", "contract", "remote"]),
                'experience_level': np.random.choice(["entry", "mid", "senior", "executive"]),
                'contact_email': contact_email,
                'contact_phone': contact_phone,
                'fraudulent': is_fraudulent
            })
        
        df = pd.DataFrame(data)
        print(f"Generated dataset with {len(df)} samples")
        print(f"Fraudulent: {df['fraudulent'].sum()}, Legitimate: {len(df) - df['fraudulent'].sum()}")
        
        return df
    
    def _generate_fraudulent_description(self):
        """Generate fraudulent job description"""
        fraudulent_phrases = [
            "URGENT! Make money fast!",
            "No experience required!",
            "Work from home and earn $$$!",
            "Easy money guaranteed!",
            "Limited time offer!",
            "Act now!",
            "Secret method revealed!",
            "Financial freedom awaits!",
            "Flexible schedule, huge profits!",
            "Join thousands of successful people!"
        ]
        
        description = " ".join(np.random.choice(fraudulent_phrases, size=np.random.randint(3, 8), replace=False))
        description += " Contact us immediately for more details. Don't miss this incredible opportunity!"
        
        return description
    
    def _generate_legitimate_description(self, title):
        """Generate legitimate job description"""
        if "engineer" in title.lower() or "developer" in title.lower():
            return f"We are seeking a skilled {title} to join our growing team. " \
                   "Responsibilities include designing and implementing software solutions, " \
                   "collaborating with cross-functional teams, and maintaining high-quality code. " \
                   "Strong problem-solving skills and attention to detail required."
        
        elif "analyst" in title.lower():
            return f"Looking for a detail-oriented {title} to analyze business data and provide insights. " \
                   "The role involves creating reports, identifying trends, and supporting data-driven decisions. " \
                   "Proficiency in SQL and Excel required, Python/R experience preferred."
        
        elif "manager" in title.lower():
            return f"Seeking an experienced {title} to lead our team and drive business growth. " \
                   "Responsibilities include strategic planning, team management, and stakeholder communication. " \
                   "Strong leadership skills and relevant industry experience required."
        
        else:
            return f"We have an exciting opportunity for a {title} in our organization. " \
                   "The successful candidate will contribute to our mission and work in a collaborative environment. " \
                   "Competitive salary and benefits package offered."
    
    def _generate_requirements(self, title):
        """Generate realistic job requirements"""
        if "engineer" in title.lower() or "developer" in title.lower():
            return "Bachelor's degree in Computer Science or related field. " \
                   "3+ years of programming experience. Knowledge of modern frameworks and tools."
        
        elif "analyst" in title.lower():
            return "Bachelor's degree in Business, Statistics, or related field. " \
                   "Strong analytical skills and experience with data analysis tools."
        
        elif "manager" in title.lower():
            return "Bachelor's degree and 5+ years of management experience. " \
                   "Excellent communication and leadership skills."
        
        else:
            return "Relevant education and experience in the field. " \
                   "Strong communication skills and ability to work in a team environment."
    
    def prepare_features(self, df):
        """Prepare features for model training"""
        print("Preprocessing data and engineering features...")
        
        # Separate features and target
        X = df.drop('fraudulent', axis=1)
        y = df['fraudulent']
        
        # Preprocess data
        X_processed = self.preprocessor.preprocess_dataframe(X)
        
        # Engineer features
        X_features = self.feature_engineer.engineer_temporal_features(X_processed)
        X_features = self.feature_engineer.engineer_text_complexity_features(X_features)
        X_features = self.feature_engineer.engineer_company_credibility_features(X_features)
        X_features = self.feature_engineer.engineer_salary_anomaly_features(X_features)
        X_features = self.feature_engineer.engineer_contact_pattern_features(X_features)
        X_features = self.feature_engineer.engineer_interaction_features(X_features)
        
        # Select numerical features only
        X_final = X_features.select_dtypes(include=[np.number])
        
        # Fill any remaining NaN values
        X_final = X_final.fillna(0)
        
        print(f"Feature engineering completed. Final feature count: {X_final.shape[1]}")
        print(f"Features: {list(X_final.columns)}")
        
        return X_final, y
    
    def train_all_models(self, X, y):
        """Train all ML models"""
        print("Starting model training...")
        print(f"Training data shape: {X.shape}")
        print(f"Class distribution: {y.value_counts().to_dict()}")
        print("-" * 60)
        
        # Train models
        results = self.model_manager.train_all_models(X, y, use_grid_search=True)
        
        return results
    
    def save_models(self, save_directory="trained_models"):
        """Save trained models"""
        print(f"Saving models to {save_directory}...")
        self.model_manager.save_models(save_directory)
        
        # Also save training metadata
        metadata = {
            'training_timestamp': datetime.now().isoformat(),
            'feature_count': len(self.model_manager.models.get('random_forest', {}).get('feature_names', [])),
            'model_configs': self.model_manager.model_configs,
            'evaluation_results': self.model_manager.evaluation_results
        }
        
        import json
        with open(f"{save_directory}/training_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print("Models and metadata saved successfully!")
    
    def run_complete_training(self):
        """Run the complete training pipeline"""
        try:
            print("Starting JobGuard Pro model training pipeline...")
            start_time = datetime.now()
            
            # Load data
            df = self.load_training_data()
            
            # Prepare features
            X, y = self.prepare_features(df)
            
            # Train models
            results = self.train_all_models(X, y)
            
            # Display results
            print("\n" + "=" * 60)
            print("TRAINING RESULTS SUMMARY")
            print("=" * 60)
            
            comparison_df = self.model_manager.get_model_comparison()
            if not comparison_df.empty:
                print(comparison_df.to_string(index=False))
            
            # Check if targets are met
            print("\nTarget Achievement:")
            for model_name, results_data in self.model_manager.evaluation_results.items():
                if 'error' not in results_data:
                    target = self.model_manager.model_configs[model_name]['target_accuracy']
                    actual = results_data['accuracy']
                    status = "✅ MET" if actual >= target else "❌ NOT MET"
                    print(f"{model_name}: {actual:.3f} (Target: {target:.3f}) {status}")
            
            # Save models
            self.save_models()
            
            # Create plots
            try:
                self.model_manager.plot_model_comparison("model_comparison.png")
                print("\nModel comparison plots saved to model_comparison.png")
            except Exception as e:
                print(f"Could not create plots: {e}")
            
            end_time = datetime.now()
            total_time = (end_time - start_time).total_seconds()
            
            print(f"\nTraining completed in {total_time:.2f} seconds")
            print("=" * 60)
            
            return results
            
        except Exception as e:
            print(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """Main training function"""
    trainer = ModelTrainer()
    results = trainer.run_complete_training()
    
    if results:
        print("Training completed successfully!")
        return True
    else:
        print("Training failed!")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)