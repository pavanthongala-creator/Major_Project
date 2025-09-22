# ml_models/management/commands/train_ml_models.py
"""
Django management command to train ML models for job fraud detection
"""

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone
from ml_models.ml_trainer import JobFraudMLTrainer
from ml_models.dataset_manager import JobFraudDatasetManager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Train machine learning models for job fraud detection'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--model',
            type=str,
            help='Specific model to train (random_forest, svm, etc.)',
        )
        parser.add_argument(
            '--tune',
            action='store_true',
            help='Perform hyperparameter tuning',
        )
        parser.add_argument(
            '--ensemble',
            action='store_true',
            help='Create ensemble model',
        )
        parser.add_argument(
            '--create-sample-data',
            action='store_true',
            help='Create sample training data if none exists',
        )
    
    def handle(self, *args, **options):
        try:
            self.stdout.write(
                self.style.SUCCESS(
                    '🚀 Starting ML model training for job fraud detection...'
                )
            )
            
            # Initialize components
            dataset_manager = JobFraudDatasetManager()
            trainer = JobFraudMLTrainer()
            
            # Check if we need to create sample data
            try:
                df = dataset_manager.collect_training_data()
                if len(df) < 10 or options['create_sample_data']:
                    self.stdout.write(
                        self.style.WARNING(
                            f'📊 Insufficient training data ({len(df)} samples). Creating sample dataset...'
                        )
                    )
                    df = dataset_manager.collect_training_data()
                    dataset_manager.save_dataset(df)
                
                self.stdout.write(
                    self.style.SUCCESS(
                        f'✅ Dataset prepared with {len(df)} samples'
                    )
                )
                
            except Exception as e:
                self.stdout.write(
                    self.style.ERROR(f'❌ Error preparing dataset: {str(e)}')
                )
                raise CommandError(f'Dataset preparation failed: {str(e)}')
            
            # Train specific model or all models
            if options['model']:
                model_name = options['model']
                if model_name not in trainer.models:
                    raise CommandError(f'Unknown model: {model_name}. Available: {list(trainer.models.keys())}')
                
                self.stdout.write(f'🔧 Training {model_name} model...')
                
                # Train single model (implement this method in trainer)
                # For now, train all and extract the specific one
                results = trainer.train_all_models()
                
                if model_name in results:
                    self.stdout.write(
                        self.style.SUCCESS(
                            f'✅ {model_name} trained successfully! '
                            f'F1 Score: {results[model_name]["f1"]:.3f}'
                        )
                    )
                else:
                    self.stdout.write(
                        self.style.ERROR(f'❌ Failed to train {model_name}')
                    )
            else:
                # Train all models
                self.stdout.write('🔧 Training all ML models...')
                results = trainer.train_all_models()
                
                self.stdout.write(
                    self.style.SUCCESS(
                        f'✅ Successfully trained {len(results)} models!'
                    )
                )
                
                # Display results
                self.stdout.write('\n📊 Model Performance Summary:')
                self.stdout.write('-' * 50)
                
                for model_name, metrics in results.items():
                    self.stdout.write(
                        f'{model_name:20} | '
                        f'Accuracy: {metrics["accuracy"]:.3f} | '
                        f'F1: {metrics["f1"]:.3f} | '
                        f'Precision: {metrics["precision"]:.3f} | '
                        f'Recall: {metrics["recall"]:.3f}'
                    )
                
                # Find best model
                best_model = max(results.keys(), key=lambda k: results[k]['f1'])
                self.stdout.write(
                    self.style.SUCCESS(
                        f'\n🏆 Best performing model: {best_model} '
                        f'(F1 Score: {results[best_model]["f1"]:.3f})'
                    )
                )
            
            # Hyperparameter tuning
            if options['tune']:
                tune_model = options['model'] if options['model'] else 'random_forest'
                self.stdout.write(f'🔍 Performing hyperparameter tuning for {tune_model}...')
                
                try:
                    tuning_results = trainer.hyperparameter_tuning(tune_model)
                    self.stdout.write(
                        self.style.SUCCESS(
                            f'✅ Hyperparameter tuning completed! '
                            f'Best CV Score: {tuning_results["best_score"]:.3f}'
                        )
                    )
                    self.stdout.write(f'Best parameters: {tuning_results["best_params"]}')
                    
                except Exception as e:
                    self.stdout.write(
                        self.style.ERROR(f'❌ Hyperparameter tuning failed: {str(e)}')
                    )
            
            # Ensemble model
            if options['ensemble']:
                self.stdout.write('🤖 Creating ensemble model...')
                
                try:
                    ensemble_results = trainer.create_ensemble_model()
                    self.stdout.write(
                        self.style.SUCCESS(
                            f'✅ Ensemble model created! '
                            f'F1 Score: {ensemble_results["f1"]:.3f}'
                        )
                    )
                    
                except Exception as e:
                    self.stdout.write(
                        self.style.ERROR(f'❌ Ensemble model creation failed: {str(e)}')
                    )
            
            # Generate performance report
            self.stdout.write('\n📈 Generating performance report...')
            report = trainer.generate_model_report()
            
            # Save report to file
            timestamp = timezone.now().strftime('%Y%m%d_%H%M%S')
            report_file = f'ml_models/reports/training_report_{timestamp}.txt'
            
            try:
                import os
                os.makedirs('ml_models/reports', exist_ok=True)
                with open(report_file, 'w') as f:
                    f.write(report)
                
                self.stdout.write(
                    self.style.SUCCESS(f'📋 Performance report saved to: {report_file}')
                )
                
            except Exception as e:
                self.stdout.write(
                    self.style.WARNING(f'⚠️ Could not save report file: {str(e)}')
                )
            
            self.stdout.write(
                self.style.SUCCESS(
                    '\n🎉 ML model training completed successfully!'
                )
            )
            
            # Usage instructions
            self.stdout.write('\n💡 Usage Instructions:')
            self.stdout.write('- Models are now available for real-time fraud detection')
            self.stdout.write('- Use the web interface to analyze job postings')
            self.stdout.write('- API endpoint available at /ml/api/predict/')
            self.stdout.write('- Retrain periodically with new data for best performance')
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Training failed: {str(e)}')
            )
            raise CommandError(f'Model training failed: {str(e)}')