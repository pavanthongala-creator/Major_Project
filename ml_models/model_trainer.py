"""
Enhanced model training module for JobGuard fraud detection
Handles large datasets and provides comprehensive training pipeline
"""
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
import joblib
import logging

logger = logging.getLogger(__name__)

class JobFraudModelTrainer:
    """
    Comprehensive model trainer for job fraud detection
    Supports multiple algorithms and handles large datasets
    """
    
    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_model = None
        self.feature_names = []
        self.label_encoders = {}
        self.tfidf_vectorizer = None
        self.scaler = None
        
    def load_dataset(self, file_path=None):
        """Load dataset from Excel or CSV file"""
        if file_path:
            self.dataset_path = file_path
            
        if not self.dataset_path:
            raise ValueError("No dataset path provided")
            
        print(f"Loading dataset from: {self.dataset_path}")
        
        try:
            # Try different methods to load the file
            if self.dataset_path.endswith('.csv'):
                self.df = pd.read_csv(self.dataset_path)
            elif self.dataset_path.endswith(('.xlsx', '.xls')):
                # Try different engines
                engines = ['openpyxl', 'xlrd']
                for engine in engines:
                    try:
                        self.df = pd.read_excel(self.dataset_path, engine=engine)
                        print(f"Successfully loaded with {engine} engine")
                        break
                    except Exception as e:
                        print(f"Failed with {engine}: {e}")
                        continue
                else:
                    raise Exception("Could not load Excel file with any engine")
            else:
                raise ValueError("Unsupported file format. Use CSV or Excel.")
                
            print(f"✅ Dataset loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"Columns: {list(self.df.columns)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            return False
    
    def explore_dataset(self):
        """Explore the dataset structure and identify key columns"""
        if self.df is None:
            print("No dataset loaded. Please load a dataset first.")
            return
            
        print("\n" + "="*50)
        print("DATASET EXPLORATION")
        print("="*50)
        
        print(f"Dataset Shape: {self.df.shape}")
        print(f"Total Records: {len(self.df)}")
        
        print(f"\nColumns ({len(self.df.columns)}):")
        for i, col in enumerate(self.df.columns, 1):
            dtype = self.df[col].dtype
            null_count = self.df[col].isnull().sum()
            unique_count = self.df[col].nunique()
            print(f"{i:2d}. {col:<25} | {str(dtype):<12} | Nulls: {null_count:>5} | Unique: {unique_count:>6}")
        
        print(f"\nFirst 3 rows:")
        print(self.df.head(3))
        
        # Look for potential target columns
        potential_targets = []
        for col in self.df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['fraud', 'fake', 'scam', 'legitimate', 'real', 'target', 'label', 'class']):
                potential_targets.append(col)
        
        print(f"\nPotential target columns: {potential_targets}")
        
        for col in potential_targets:
            print(f"\nValues in '{col}':")
            print(self.df[col].value_counts())
            
        # Look for text columns
        text_columns = []
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                sample_value = str(self.df[col].dropna().iloc[0]) if not self.df[col].dropna().empty else ""
                if len(sample_value) > 50:  # Likely text content
                    text_columns.append(col)
        
        print(f"\nPotential text columns: {text_columns}")
        
        return {
            'potential_targets': potential_targets,
            'text_columns': text_columns,
            'shape': self.df.shape,
            'columns': list(self.df.columns)
        }
    
    def prepare_features(self, target_column, text_columns=None, categorical_columns=None, numerical_columns=None):
        """Prepare features for model training"""
        if self.df is None:
            raise ValueError("No dataset loaded")
            
        if target_column not in self.df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        print(f"\n" + "="*50)
        print("FEATURE PREPARATION")
        print("="*50)
        
        # Prepare target variable
        y = self.df[target_column].copy()
        
        # Handle different target formats
        if y.dtype == 'object':
            # Map common fraud labels to binary
            fraud_labels = ['fraud', 'fraudulent', 'fake', 'scam', '1', 'yes', 'true']
            legitimate_labels = ['legitimate', 'real', 'valid', '0', 'no', 'false']
            
            y_mapped = y.copy()
            for label in fraud_labels:
                y_mapped = y_mapped.replace(label, 1)
            for label in legitimate_labels:
                y_mapped = y_mapped.replace(label, 0)
                
            # Convert to numeric
            y = pd.to_numeric(y_mapped, errors='coerce')
        
        # Remove rows with invalid target values
        valid_mask = ~y.isnull()
        y = y[valid_mask]
        X_df = self.df[valid_mask].copy()
        
        print(f"Target distribution:")
        print(f"Legitimate (0): {(y == 0).sum()}")
        print(f"Fraudulent (1): {(y == 1).sum()}")
        print(f"Total valid records: {len(y)}")
        
        # Prepare features
        feature_list = []
        
        # Auto-detect columns if not specified
        if text_columns is None:
            text_columns = []
            for col in X_df.columns:
                if col != target_column and X_df[col].dtype == 'object':
                    sample_values = X_df[col].dropna().head(3).astype(str)
                    avg_length = sample_values.str.len().mean()
                    if avg_length > 50:  # Likely text content
                        text_columns.append(col)
        
        if categorical_columns is None:
            categorical_columns = []
            for col in X_df.columns:
                if col != target_column and X_df[col].dtype == 'object' and col not in text_columns:
                    if X_df[col].nunique() < 50:  # Reasonable number of categories
                        categorical_columns.append(col)
        
        if numerical_columns is None:
            numerical_columns = []
            for col in X_df.columns:
                if col != target_column and X_df[col].dtype in ['int64', 'float64']:
                    numerical_columns.append(col)
        
        print(f"Text columns: {text_columns}")
        print(f"Categorical columns: {categorical_columns}")
        print(f"Numerical columns: {numerical_columns}")
        
        # Process text features
        if text_columns:
            print("Processing text features...")
            text_content = []
            for idx in X_df.index:
                combined_text = " ".join([str(X_df.loc[idx, col]) for col in text_columns if pd.notna(X_df.loc[idx, col])])
                text_content.append(combined_text)
            
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            
            text_features = self.tfidf_vectorizer.fit_transform(text_content)
            text_feature_names = [f"tfidf_{i}" for i in range(text_features.shape[1])]
            feature_list.append(('text', text_features, text_feature_names))
        
        # Process categorical features
        if categorical_columns:
            print("Processing categorical features...")
            categorical_features = []
            categorical_feature_names = []
            
            for col in categorical_columns:
                le = LabelEncoder()
                # Fill missing values
                col_filled = X_df[col].fillna('Unknown')
                encoded = le.fit_transform(col_filled.astype(str))
                categorical_features.append(encoded.reshape(-1, 1))
                categorical_feature_names.append(col)
                self.label_encoders[col] = le
            
            if categorical_features:
                categorical_array = np.hstack(categorical_features)
                feature_list.append(('categorical', categorical_array, categorical_feature_names))
        
        # Process numerical features
        if numerical_columns:
            print("Processing numerical features...")
            numerical_features = X_df[numerical_columns].fillna(0).values
            self.scaler = StandardScaler()
            numerical_features = self.scaler.fit_transform(numerical_features)
            feature_list.append(('numerical', numerical_features, numerical_columns))
        
        # Combine all features
        if feature_list:
            from scipy.sparse import hstack, csr_matrix
            
            combined_features = []
            combined_feature_names = []
            
            for feature_type, features, names in feature_list:
                if hasattr(features, 'toarray'):  # Sparse matrix
                    combined_features.append(features)
                else:  # Dense array
                    combined_features.append(csr_matrix(features))
                combined_feature_names.extend(names)
            
            X = hstack(combined_features)
            self.feature_names = combined_feature_names
        else:
            raise ValueError("No features could be extracted from the dataset")
        
        print(f"Final feature matrix shape: {X.shape}")
        print(f"Total features: {len(self.feature_names)}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        return True
    
    def train_models(self, algorithms=['RandomForest', 'LogisticRegression']):
        """Train multiple models and compare performance"""
        if self.X_train is None:
            raise ValueError("Features not prepared. Call prepare_features() first.")
        
        print(f"\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Define algorithms
        algorithm_configs = {
            'RandomForest': {
                'model': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'lbfgs']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, class_weight='balanced', probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        
        best_score = 0
        best_model_name = None
        
        for algo_name in algorithms:
            if algo_name not in algorithm_configs:
                print(f"Unknown algorithm: {algo_name}")
                continue
                
            print(f"\nTraining {algo_name}...")
            
            config = algorithm_configs[algo_name]
            
            # Grid search for best parameters
            print(f"Performing grid search for {algo_name}...")
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=3,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            best_model = grid_search.best_estimator_
            
            # Evaluate model
            train_score = best_model.score(self.X_train, self.y_train)
            test_score = best_model.score(self.X_test, self.y_test)
            
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
            
            auc_score = roc_auc_score(self.y_test, y_pred_proba)
            
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Training accuracy: {train_score:.4f}")
            print(f"Test accuracy: {test_score:.4f}")
            print(f"AUC score: {auc_score:.4f}")
            
            # Store model
            self.models[algo_name] = {
                'model': best_model,
                'train_score': train_score,
                'test_score': test_score,
                'auc_score': auc_score,
                'best_params': grid_search.best_params_
            }
            
            # Track best model
            if auc_score > best_score:
                best_score = auc_score
                best_model_name = algo_name
                self.best_model = best_model
        
        print(f"\n🏆 Best model: {best_model_name} (AUC: {best_score:.4f})")
        
        # Detailed evaluation of best model
        if self.best_model:
            print(f"\n" + "="*50)
            print(f"DETAILED EVALUATION - {best_model_name}")
            print("="*50)
            
            y_pred = self.best_model.predict(self.X_test)
            
            print("Classification Report:")
            print(classification_report(self.y_test, y_pred))
            
            print("Confusion Matrix:")
            cm = confusion_matrix(self.y_test, y_pred)
            print(cm)
            
            # Feature importance (if available)
            if hasattr(self.best_model, 'feature_importances_'):
                feature_importance = self.best_model.feature_importances_
                top_features = sorted(zip(self.feature_names, feature_importance), 
                                    key=lambda x: x[1], reverse=True)[:20]
                
                print("\nTop 20 Most Important Features:")
                for i, (feature, importance) in enumerate(top_features, 1):
                    print(f"{i:2d}. {feature:<30} {importance:.4f}")
        
        return self.models
    
    def save_model(self, model_name=None, save_dir='trained_models'):
        """Save the best model and preprocessors"""
        if self.best_model is None:
            raise ValueError("No trained model to save")
        
        os.makedirs(save_dir, exist_ok=True)
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"job_fraud_model_{timestamp}.pkl"
        
        model_path = os.path.join(save_dir, model_name)
        
        # Prepare model package
        model_package = {
            'model': self.best_model,
            'tfidf': self.tfidf_vectorizer,
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'accuracy': self.models[list(self.models.keys())[0]]['test_score'],
            'auc_score': max([model['auc_score'] for model in self.models.values()]),
            'training_date': datetime.now().isoformat(),
            'dataset_info': {
                'shape': self.df.shape if self.df is not None else None,
                'train_size': self.X_train.shape[0] if self.X_train is not None else None,
                'test_size': self.X_test.shape[0] if self.X_test is not None else None
            }
        }
        
        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(model_package, f)
        
        print(f"✅ Model saved to: {model_path}")
        print(f"Model info:")
        print(f"  - Test Accuracy: {model_package['accuracy']:.4f}")
        print(f"  - AUC Score: {model_package['auc_score']:.4f}")
        print(f"  - Training Date: {model_package['training_date']}")
        
        return model_path

def train_model_from_dataset(dataset_path, target_column=None):
    """
    Convenience function to train a model from a dataset
    """
    trainer = JobFraudModelTrainer()
    
    # Load dataset
    if not trainer.load_dataset(dataset_path):
        return None
    
    # Explore dataset
    exploration = trainer.explore_dataset()
    
    # Auto-detect target column if not provided
    if target_column is None:
        potential_targets = exploration['potential_targets']
        if potential_targets:
            target_column = potential_targets[0]
            print(f"Using '{target_column}' as target column")
        else:
            print("❌ Could not auto-detect target column. Please specify target_column parameter.")
            return None
    
    # Prepare features
    if not trainer.prepare_features(target_column):
        return None
    
    # Train models
    models = trainer.train_models(['RandomForest', 'LogisticRegression'])
    
    # Save best model
    model_path = trainer.save_model()
    
    return {
        'trainer': trainer,
        'models': models,
        'model_path': model_path,
        'exploration': exploration
    }

if __name__ == "__main__":
    # Example usage
    dataset_path = r"c:\Users\Dell\Desktop\Major_Project\ml_models\datasets\Sheet1.xlsx"
    
    print("Starting model training pipeline...")
    result = train_model_from_dataset(dataset_path)
    
    if result:
        print("\n🎉 Training completed successfully!")
        print(f"Model saved to: {result['model_path']}")
    else:
        print("\n❌ Training failed. Please check your dataset.")