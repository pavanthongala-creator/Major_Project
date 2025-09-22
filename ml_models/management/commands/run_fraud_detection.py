from django.core.management.base import BaseCommand
from ml_models.job_fraud_predictor import predict_all_unanalyzed_jobs, get_predictor
import logging

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Run fraud detection on all unanalyzed job postings'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--force-reload',
            action='store_true',
            help='Force reload the ML model',
        )
    
    def handle(self, *args, **options):
        try:
            self.stdout.write("Starting fraud detection analysis...")
            
            if options['force_reload']:
                global _predictor
                _predictor = None
                self.stdout.write("Forcing model reload...")
            
            predictor = get_predictor()
            
            if not predictor.is_loaded:
                self.style.ERROR("Model could not be loaded. Please check model file.")
                return
            
            self.stdout.write(f"Model loaded with accuracy: {predictor.accuracy:.4f}")
            
            # Run predictions
            successful_predictions = predict_all_unanalyzed_jobs()
            
            self.stdout.write(
                self.style.SUCCESS(
                    f'Successfully analyzed {successful_predictions} job postings'
                )
            )
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'Error during fraud detection: {e}')
            )
            logger.error(f"Fraud detection command error: {e}")