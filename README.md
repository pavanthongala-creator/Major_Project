# JobGuard Pro - Fake Job Posting Detection System

## Project Overview

JobGuard Pro is a comprehensive web-based system that employs multiple machine learning algorithms to identify and classify fake job postings with high accuracy. This system provides real-time fraud detection capabilities to protect job seekers from fraudulent job opportunities.

## Abstract

In today's digital recruitment landscape, the proliferation of fraudulent job postings poses significant risks to job seekers, making automated fraud detection a critical necessity. This study presents JobGuard Pro, a comprehensive web-based system that employs multiple machine learning algorithms to identify and classify fake job postings with high accuracy.

Our methodology involves implementing and comparing four distinct data mining techniques:
- **Random Forest Classifier** (85-90% accuracy)
- **Support Vector Machine (SVM)** (80-85% accuracy) 
- **Logistic Regression** (75-80% accuracy)
- **Naive Bayes** (70-75% accuracy)

## Key Features

### 🔐 Authentication System
- Email-based user authentication
- Role-based access control (Job Seekers, HR Professionals, Administrators)
- Secure user profile management

### 🤖 Machine Learning Models
- Four trained ML algorithms for comparison
- Real-time job posting analysis
- Confidence scoring system
- Advanced NLP text processing

### 📊 Dashboard & Analytics
- Role-specific dashboards
- Interactive visualization charts
- Prediction results display
- Performance metrics tracking

### 🚀 Real-time Detection API
- REST API endpoints for job analysis
- Batch processing capabilities
- Detailed fraud indicators
- Actionable recommendations

### 📈 Reporting System
- Comprehensive analysis reports
- PDF and web format reports
- Trend analysis
- Fraud pattern insights

## Technology Stack

- **Backend**: Django 5.2.5, Django REST Framework
- **Database**: SQLite
- **ML Libraries**: scikit-learn, pandas, numpy
- **NLP**: NLTK, TextBlob, spaCy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Frontend**: HTML5, CSS3, JavaScript
- **Deployment**: Gunicorn, WhiteNoise

## Project Structure

```
jobguard_pro/
├── authentication/          # User authentication and roles
├── ml_models/              # ML algorithms and training
│   ├── trained_models/     # Saved model files
│   └── datasets/          # Training datasets
├── dashboard/             # User dashboards
├── api/                  # REST API endpoints
├── reports/              # Report generation
├── static/               # Static files (CSS, JS, Images)
├── templates/            # HTML templates
├── media/                # User uploaded files
└── jobguard_pro/         # Main project settings
```

## Installation & Setup

### Prerequisites
- Python 3.11+
- Virtual Environment

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Major_Project
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv jobguard_env
   # On Windows
   jobguard_env\bin\Activate.ps1
   # On Linux/Mac
   source jobguard_env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run database migrations**
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

5. **Create superuser**
   ```bash
   python manage.py createsuperuser
   ```

6. **Start development server**
   ```bash
   python manage.py runserver
   ```

## Usage

### For Job Seekers
- Register/Login to the platform
- Submit job postings for fraud analysis
- View prediction results with confidence scores
- Access detailed analysis reports

### For HR Professionals
- Bulk analysis of job postings
- Company-specific fraud patterns
- Integration with recruitment systems

### For Administrators
- System monitoring and analytics
- User management
- Model performance tracking
- System configuration

## API Endpoints

### Authentication
- `POST /api/auth/register/` - User registration
- `POST /api/auth/login/` - User login
- `POST /api/auth/logout/` - User logout

### Job Analysis
- `POST /api/analyze/single/` - Analyze single job posting
- `POST /api/analyze/batch/` - Batch analysis
- `GET /api/results/{id}/` - Get analysis results

### Reports
- `GET /api/reports/` - List analysis reports
- `GET /api/reports/{id}/pdf/` - Download PDF report

## Machine Learning Pipeline

### Data Preprocessing
1. Text cleaning and normalization
2. Feature extraction from job descriptions
3. Company profile analysis
4. Salary range validation
5. Contact information verification

### Model Training
1. **Random Forest**: Ensemble method with high accuracy
2. **SVM**: Support Vector Machine for classification
3. **Logistic Regression**: Statistical classification model
4. **Naive Bayes**: Probabilistic classifier

### Fraud Detection Indicators
- Unrealistic salary claims
- Suspicious contact methods
- Incomplete company information
- Deceptive job descriptions
- Location inconsistencies

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or support, please contact the development team.

## Future Enhancements

- Deep learning models integration
- Multi-language support
- Advanced NLP techniques
- Real-time job board integration
- Mobile application
- Advanced threat intelligence