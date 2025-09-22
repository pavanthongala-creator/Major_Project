# ml_models/dataset_upload.py
"""
Dataset upload and model retraining functionality
"""

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from django.conf import settings
from django.core.files.uploadedfile import InMemoryUploadedFile
from .dataset_manager import JobFraudDatasetManager
from .ml_trainer import JobFraudMLTrainer
from .models import MLModel

logger = logging.getLogger(__name__)

class DatasetUploader:
    """
    Handles dataset upload, validation, and model retraining
    """
    
    def __init__(self):
        self.dataset_manager = JobFraudDatasetManager()
        self.ml_trainer = JobFraudMLTrainer()
        self.dataset_dir = getattr(settings, 'DATASETS_DIR', 'ml_models/datasets')
        os.makedirs(self.dataset_dir, exist_ok=True)
    
    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate uploaded dataset format and content
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'info': {}
        }
        
        # Required columns for job fraud detection
        required_columns = [
            'title', 'company_name', 'description', 'label'
        ]
        
        # Optional but recommended columns
        optional_columns = [
            'location', 'salary_min', 'salary_max', 'employment_type',
            'experience_level', 'benefits', 'requirements', 'contact_email',
            'application_url', 'posted_date'
        ]
        
        # Check required columns
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            validation_results['is_valid'] = False
            validation_results['errors'].append(f"Missing required columns: {missing_required}")
        
        # Check optional columns
        missing_optional = [col for col in optional_columns if col not in df.columns]
        if missing_optional:
            validation_results['warnings'].append(f"Missing optional columns: {missing_optional}")
        
        # Validate label column
        if 'label' in df.columns:
            unique_labels = df['label'].unique()
            expected_labels = ['legitimate', 'fraudulent', 'suspicious']
            invalid_labels = [label for label in unique_labels if label not in expected_labels]
            
            if invalid_labels:
                validation_results['is_valid'] = False
                validation_results['errors'].append(
                    f"Invalid labels found: {invalid_labels}. "
                    f"Expected: {expected_labels}"
                )
            
            # Label distribution
            label_distribution = df['label'].value_counts().to_dict()
            validation_results['info']['label_distribution'] = label_distribution
        
        # Dataset size validation
        if len(df) < 100:
            validation_results['warnings'].append("Dataset is quite small (< 100 rows). Consider adding more data for better model performance.")
        elif len(df) < 50:
            validation_results['is_valid'] = False
            validation_results['errors'].append("Dataset too small (< 50 rows). Minimum 50 rows required for training.")
        
        # Check for missing values
        missing_data = df.isnull().sum()
        critical_missing = missing_data[required_columns].sum()
        
        if critical_missing > 0:
            validation_results['warnings'].append(f"Missing values in critical columns: {missing_data[missing_data > 0].to_dict()}")
        
        validation_results['info'].update({
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'column_names': list(df.columns),
            'missing_values': missing_data.to_dict()
        })
        
        return validation_results
    
    def process_uploaded_file(self, uploaded_file: InMemoryUploadedFile) -> Dict[str, any]:
        """
        Process uploaded CSV file and validate it
        """
        try:
            # Read the uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
                df = pd.read_excel(uploaded_file)
            else:
                return {
                    'success': False,
                    'error': 'Unsupported file format. Please upload CSV or Excel files.'
                }
            
            # Validate the dataset
            validation = self.validate_dataset(df)
            
            if not validation['is_valid']:
                return {
                    'success': False,
                    'error': 'Dataset validation failed',
                    'validation_results': validation
                }
            
            # Save the dataset
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"uploaded_dataset_{timestamp}.csv"
            filepath = os.path.join(self.dataset_dir, filename)
            
            df.to_csv(filepath, index=False)
            
            return {
                'success': True,
                'message': 'Dataset uploaded and validated successfully',
                'filepath': filepath,
                'filename': filename,
                'validation_results': validation,
                'dataset_info': {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'file_size': uploaded_file.size
                }
            }
            
        except Exception as e:
            logger.error(f"Error processing uploaded file: {str(e)}")
            return {
                'success': False,
                'error': f'Error processing file: {str(e)}'
            }
    
    def combine_datasets(self, new_dataset_path: str, retrain: bool = True) -> Dict[str, any]:
        """
        Combine new dataset with existing data and optionally retrain models
        """
        try:
            # Load new dataset
            new_df = pd.read_csv(new_dataset_path)
            
            # Load existing data
            existing_df = self.dataset_manager.collect_training_data()
            
            # Combine datasets
            if not existing_df.empty:
                # Ensure column alignment
                common_columns = list(set(new_df.columns) & set(existing_df.columns))
                combined_df = pd.concat([
                    existing_df[common_columns],
                    new_df[common_columns]
                ], ignore_index=True)
                
                # Remove duplicates
                initial_size = len(combined_df)
                combined_df = combined_df.drop_duplicates()
                duplicates_removed = initial_size - len(combined_df)
            else:
                combined_df = new_df
                duplicates_removed = 0
            
            # Save combined dataset
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            combined_filename = f"combined_dataset_{timestamp}.csv"
            combined_filepath = os.path.join(self.dataset_dir, combined_filename)
            combined_df.to_csv(combined_filepath, index=False)
            
            result = {
                'success': True,
                'message': 'Datasets combined successfully',
                'combined_filepath': combined_filepath,
                'combined_filename': combined_filename,
                'stats': {
                    'new_dataset_rows': len(new_df),
                    'existing_dataset_rows': len(existing_df) if not existing_df.empty else 0,
                    'combined_rows': len(combined_df),
                    'duplicates_removed': duplicates_removed
                }
            }
            
            # Retrain models if requested
            if retrain:
                training_result = self.retrain_models(combined_filepath)
                result['training_result'] = training_result
            
            return result
            
        except Exception as e:
            logger.error(f"Error combining datasets: {str(e)}")
            return {
                'success': False,
                'error': f'Error combining datasets: {str(e)}'
            }
    
    def retrain_models(self, dataset_path: str) -> Dict[str, any]:
        """
        Retrain all ML models with new dataset
        """
        try:
            # Load dataset
            df = pd.read_csv(dataset_path)
            
            # Prepare features and labels
            X, y = self.dataset_manager.prepare_features(df)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train models
            training_results = self.ml_trainer.train_all_models(X_train, X_test, y_train, y_test)
            
            # Update database with new model information
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            for model_name, results in training_results.items():
                # Save or update model record
                ml_model, created = MLModel.objects.get_or_create(
                    name=f"enhanced_{model_name}",
                    defaults={
                        'algorithm': model_name,
                        'version': timestamp,
                        'accuracy': results.get('accuracy', 0),
                        'precision': results.get('precision', 0),
                        'recall': results.get('recall', 0),
                        'f1_score': results.get('f1_score', 0),
                        'training_date': datetime.now(),
                        'is_active': True,
                        'model_path': results.get('model_path', ''),
                        'feature_names': results.get('feature_names', []),
                        'hyperparameters': results.get('hyperparameters', {})
                    }
                )
                
                if not created:
                    # Update existing model
                    ml_model.version = timestamp
                    ml_model.accuracy = results.get('accuracy', ml_model.accuracy)
                    ml_model.precision = results.get('precision', ml_model.precision)
                    ml_model.recall = results.get('recall', ml_model.recall)
                    ml_model.f1_score = results.get('f1_score', ml_model.f1_score)
                    ml_model.training_date = datetime.now()
                    ml_model.model_path = results.get('model_path', ml_model.model_path)
                    ml_model.save()
            
            return {
                'success': True,
                'message': 'Models retrained successfully',
                'training_results': training_results,
                'dataset_used': dataset_path,
                'training_timestamp': timestamp
            }
            
        except Exception as e:
            logger.error(f"Error retraining models: {str(e)}")
            return {
                'success': False,
                'error': f'Error retraining models: {str(e)}'
            }
    
    def get_dataset_info(self) -> Dict[str, any]:
        """
        Get information about available datasets
        """
        try:
            datasets = []
            
            for filename in os.listdir(self.dataset_dir):
                if filename.endswith('.csv'):
                    filepath = os.path.join(self.dataset_dir, filename)
                    df = pd.read_csv(filepath)
                    
                    datasets.append({
                        'filename': filename,
                        'filepath': filepath,
                        'rows': len(df),
                        'columns': len(df.columns),
                        'size_mb': round(os.path.getsize(filepath) / (1024 * 1024), 2),
                        'created_date': datetime.fromtimestamp(os.path.getctime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                    })
            
            return {
                'success': True,
                'datasets': datasets,
                'total_datasets': len(datasets)
            }
            
        except Exception as e:
            logger.error(f"Error getting dataset info: {str(e)}")
            return {
                'success': False,
                'error': f'Error getting dataset info: {str(e)}'
            }