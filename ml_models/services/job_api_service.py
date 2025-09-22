# ml_models/services/job_api_service.py
"""
Real-time Job API Integration Service
Fetches live job postings from various APIs
"""

import requests
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class JobAPIService:
    """Service to fetch real-time job postings from various APIs"""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'JobGuard-Pro/1.0 (Job Fraud Detection System)'
        })
    
    def fetch_adzuna_jobs(self, country: str = 'us', max_results: int = 50) -> List[Dict]:
        """
        Fetch jobs from Adzuna API (free tier available)
        Note: Requires API key for production use
        """
        jobs = []
        try:
            # Using Adzuna's demo endpoint (limited results)
            url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
            params = {
                'app_id': 'your_app_id',  # Replace with actual API key
                'app_key': 'your_app_key',  # Replace with actual API key
                'results_per_page': min(max_results, 50),
                'what': 'software',  # Default search term
                'content-type': 'application/json'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                for job in data.get('results', []):
                    formatted_job = self._format_adzuna_job(job)
                    if formatted_job:
                        jobs.append(formatted_job)
                        
        except Exception as e:
            logger.error(f"Error fetching Adzuna jobs: {e}")
            
        return jobs
    
    def fetch_themuseapi_jobs(self, max_results: int = 50) -> List[Dict]:
        """
        Fetch jobs from The Muse API (free, no API key required)
        """
        jobs = []
        try:
            url = "https://www.themuse.com/api/public/jobs"
            params = {
                'page': 1,
                'descending': 'true',
                'api_key': 'public'  # Public API
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                for job in data.get('results', [])[:max_results]:
                    formatted_job = self._format_muse_job(job)
                    if formatted_job:
                        jobs.append(formatted_job)
                        
        except Exception as e:
            logger.error(f"Error fetching The Muse jobs: {e}")
            
        return jobs
    
    def fetch_remoteok_jobs(self, max_results: int = 50) -> List[Dict]:
        """
        Fetch jobs from RemoteOK API (free, no API key required)
        """
        jobs = []
        try:
            url = "https://remoteok.io/api"
            
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                # Skip the first element as it's metadata
                for job in data[1:max_results+1]:
                    if isinstance(job, dict):
                        formatted_job = self._format_remoteok_job(job)
                        if formatted_job:
                            jobs.append(formatted_job)
                        
        except Exception as e:
            logger.error(f"Error fetching RemoteOK jobs: {e}")
            
        return jobs
    
    def fetch_github_jobs(self, max_results: int = 50) -> List[Dict]:
        """
        Fetch jobs from GitHub-style APIs (using a demo endpoint)
        """
        jobs = []
        try:
            # Using a demo/sample endpoint since GitHub Jobs API was discontinued
            # You can replace this with other job APIs like Reed, Indeed, etc.
            sample_jobs = self._generate_sample_jobs(max_results)
            jobs.extend(sample_jobs)
                        
        except Exception as e:
            logger.error(f"Error fetching GitHub-style jobs: {e}")
            
        return jobs
    
    def _format_adzuna_job(self, job: Dict) -> Optional[Dict]:
        """Format Adzuna API response to our standard format"""
        try:
            return {
                'id': job.get('id', ''),
                'title': job.get('title', ''),
                'description': job.get('description', ''),
                'company_name': job.get('company', {}).get('display_name', ''),
                'location': job.get('location', {}).get('display_name', ''),
                'salary_min': job.get('salary_min', 0),
                'salary_max': job.get('salary_max', 0),
                'employment_type': 'Full-time',  # Default
                'remote_work': 'remote' in job.get('title', '').lower(),
                'source': 'Adzuna',
                'posted_date': datetime.now().isoformat(),
                'url': job.get('redirect_url', ''),
                'requirements': '',
                'benefits': '',
                'department': '',
                'required_skills': '',
                'education_level': '',
                'industry': job.get('category', {}).get('label', 'Technology'),
                'experience_level': 0
            }
        except Exception as e:
            logger.error(f"Error formatting Adzuna job: {e}")
            return None
    
    def _format_muse_job(self, job: Dict) -> Optional[Dict]:
        """Format The Muse API response to our standard format"""
        try:
            company = job.get('company', {})
            levels = job.get('levels', [])
            experience_level = 0
            if levels:
                level_map = {'internship': 0, 'entry': 1, 'mid': 3, 'senior': 5, 'lead': 8}
                experience_level = level_map.get(levels[0].get('name', '').lower(), 0)
            
            return {
                'id': str(job.get('id', '')),
                'title': job.get('name', ''),
                'description': job.get('contents', ''),
                'company_name': company.get('name', ''),
                'location': ', '.join([loc.get('name', '') for loc in job.get('locations', [])]),
                'salary_min': 0,  # Muse doesn't always provide salary
                'salary_max': 0,
                'employment_type': job.get('type', 'Full-time'),
                'remote_work': any('remote' in loc.get('name', '').lower() for loc in job.get('locations', [])),
                'source': 'The Muse',
                'posted_date': job.get('publication_date', datetime.now().isoformat()),
                'url': job.get('refs', {}).get('landing_page', ''),
                'requirements': '',
                'benefits': '',
                'department': ', '.join([cat.get('name', '') for cat in job.get('categories', [])]),
                'required_skills': '',
                'education_level': '',
                'industry': ', '.join([cat.get('name', '') for cat in job.get('categories', [])]),
                'experience_level': experience_level
            }
        except Exception as e:
            logger.error(f"Error formatting Muse job: {e}")
            return None
    
    def _format_remoteok_job(self, job: Dict) -> Optional[Dict]:
        """Format RemoteOK API response to our standard format"""
        try:
            return {
                'id': str(job.get('id', '')),
                'title': job.get('position', ''),
                'description': job.get('description', ''),
                'company_name': job.get('company', ''),
                'location': 'Remote',
                'salary_min': job.get('salary_min', 0) or 0,
                'salary_max': job.get('salary_max', 0) or 0,
                'employment_type': 'Full-time',
                'remote_work': True,
                'source': 'RemoteOK',
                'posted_date': datetime.fromtimestamp(job.get('date', time.time())).isoformat(),
                'url': job.get('url', ''),
                'requirements': '',
                'benefits': '',
                'department': '',
                'required_skills': ', '.join(job.get('tags', [])),
                'education_level': '',
                'industry': 'Technology',
                'experience_level': 2  # Default mid-level
            }
        except Exception as e:
            logger.error(f"Error formatting RemoteOK job: {e}")
            return None
    
    def _generate_sample_jobs(self, count: int) -> List[Dict]:
        """Generate realistic sample jobs when APIs are not available"""
        sample_jobs = []
        
        job_templates = [
            {
                'title': 'Senior Software Engineer',
                'company_name': 'TechCorp Inc',
                'description': 'Join our engineering team to build scalable web applications using modern technologies.',
                'location': 'San Francisco, CA',
                'salary_min': 120000,
                'salary_max': 180000,
                'industry': 'Technology',
                'experience_level': 5
            },
            {
                'title': 'Data Scientist',
                'company_name': 'DataFlow Solutions',
                'description': 'Analyze large datasets and build machine learning models to drive business insights.',
                'location': 'New York, NY',
                'salary_min': 95000,
                'salary_max': 140000,
                'industry': 'Data Science',
                'experience_level': 3
            },
            {
                'title': 'Product Manager',
                'company_name': 'StartupX',
                'description': 'Lead product development and work with cross-functional teams to deliver exceptional user experiences.',
                'location': 'Austin, TX',
                'salary_min': 110000,
                'salary_max': 160000,
                'industry': 'Technology',
                'experience_level': 4
            },
            {
                'title': 'DevOps Engineer',
                'company_name': 'CloudFirst Systems',
                'description': 'Manage CI/CD pipelines and cloud infrastructure to ensure reliable deployment and scaling.',
                'location': 'Seattle, WA',
                'salary_min': 100000,
                'salary_max': 150000,
                'industry': 'Technology',
                'experience_level': 4
            },
            {
                'title': 'UX Designer',
                'company_name': 'DesignStudio Pro',
                'description': 'Create intuitive user interfaces and conduct user research to improve product usability.',
                'location': 'Los Angeles, CA',
                'salary_min': 85000,
                'salary_max': 125000,
                'industry': 'Design',
                'experience_level': 3
            }
        ]
        
        for i in range(min(count, len(job_templates) * 10)):
            template = job_templates[i % len(job_templates)]
            job = template.copy()
            job.update({
                'id': f'sample_{i+1}',
                'employment_type': 'Full-time',
                'remote_work': i % 3 == 0,  # Every 3rd job is remote
                'source': 'JobGuard Sample',
                'posted_date': (datetime.now() - timedelta(days=i)).isoformat(),
                'url': f'https://example.com/jobs/{i+1}',
                'requirements': 'Bachelor\'s degree or equivalent experience',
                'benefits': 'Health insurance, 401k, flexible PTO',
                'department': template['industry'],
                'required_skills': 'Communication, Problem-solving, Team collaboration',
                'education_level': 'Bachelor\'s'
            })
            sample_jobs.append(job)
        
        return sample_jobs
    
    def fetch_all_jobs(self, max_per_source: int = 20) -> List[Dict]:
        """Fetch jobs from all available sources"""
        all_jobs = []
        
        # Try each API source
        sources = [
            ('RemoteOK', self.fetch_remoteok_jobs),
            ('The Muse', self.fetch_themuseapi_jobs),
            ('Sample Jobs', self.fetch_github_jobs),
        ]
        
        for source_name, fetch_func in sources:
            try:
                jobs = fetch_func(max_per_source)
                logger.info(f"Fetched {len(jobs)} jobs from {source_name}")
                all_jobs.extend(jobs)
            except Exception as e:
                logger.error(f"Failed to fetch from {source_name}: {e}")
        
        # If no real jobs were fetched, ensure we have sample data
        if len(all_jobs) < 10:
            sample_jobs = self._generate_sample_jobs(30)
            all_jobs.extend(sample_jobs)
        
        return all_jobs[:100]  # Limit to 100 jobs maximum


# Singleton instance
job_api_service = JobAPIService()