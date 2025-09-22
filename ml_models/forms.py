from django import forms
from .models import JobPosting

class DatasetUploadForm(forms.Form):
    """Form for uploading datasets for model training"""
    
    dataset_file = forms.FileField(
        label="Dataset File",
        help_text="Upload a CSV or Excel file containing job postings data",
        widget=forms.FileInput(attrs={
            'class': 'form-control',
            'accept': '.csv,.xlsx,.xls'
        })
    )
    
    def clean_dataset_file(self):
        file = self.cleaned_data['dataset_file']
        
        # Check file extension
        if not file.name.lower().endswith(('.csv', '.xlsx', '.xls')):
            raise forms.ValidationError("Please upload a CSV or Excel file")
        
        # Check file size (max 10MB)
        if file.size > 10 * 1024 * 1024:
            raise forms.ValidationError("File size must be less than 10MB")
        
        return file

class JobPostingForm(forms.Form):
    """Form for single job posting prediction"""
    
    title = forms.CharField(
        max_length=200,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter job title...'
        })
    )
    
    description = forms.CharField(
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 4,
            'placeholder': 'Enter job description...'
        })
    )
    
    requirements = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 3,
            'placeholder': 'Enter job requirements...'
        })
    )
    
    salary_min = forms.DecimalField(
        max_digits=10,
        decimal_places=2,
        required=False,
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Minimum salary'
        })
    )
    
    salary_max = forms.DecimalField(
        max_digits=10,
        decimal_places=2,
        required=False,
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Maximum salary'
        })
    )
    
    experience_level = forms.IntegerField(
        min_value=0,
        max_value=50,
        required=False,
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Years of experience required'
        })
    )
    
    employment_type = forms.ChoiceField(
        choices=[
            ('Full-time', 'Full-time'),
            ('Part-time', 'Part-time'),
            ('Contract', 'Contract'),
            ('Temporary', 'Temporary'),
            ('Internship', 'Internship'),
            ('Freelance', 'Freelance'),
        ],
        widget=forms.Select(attrs={'class': 'form-control'})
    )
    
    location = forms.CharField(
        max_length=100,
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Job location'
        })
    )
    
    remote_work = forms.BooleanField(
        required=False,
        widget=forms.CheckboxInput(attrs={
            'class': 'form-check-input'
        })
    )
    
    company_name = forms.CharField(
        max_length=100,
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Company name'
        })
    )
    
    benefits = forms.CharField(
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Employee benefits (e.g., health insurance, 401k)'
        })
    )
    
    department = forms.CharField(
        max_length=100,
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Department (e.g., Engineering, Sales, Marketing)'
        })
    )
    
    required_skills = forms.CharField(
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Required skills (e.g., Python, SQL, Communication)'
        })
    )
    
    education_level = forms.ChoiceField(
        choices=[
            ('', 'Select education level'),
            ('High School', 'High School'),
            ("Bachelor's", "Bachelor's Degree"),
            ("Master's", "Master's Degree"),
            ('PhD', 'PhD'),
            ('Associate', 'Associate Degree'),
            ('Certificate', 'Certificate/Diploma'),
            ('None', 'No specific requirement'),
        ],
        required=False,
        widget=forms.Select(attrs={'class': 'form-control'})
    )
    
    industry = forms.CharField(
        max_length=100,
        required=False,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Industry (e.g., Technology, Healthcare, Finance)'
        })
    )
    
    def clean(self):
        cleaned_data = super().clean()
        salary_min = cleaned_data.get('salary_min')
        salary_max = cleaned_data.get('salary_max')
        
        if salary_min and salary_max and salary_min > salary_max:
            raise forms.ValidationError("Minimum salary cannot be greater than maximum salary")
        
        return cleaned_data

class ModelTrainingForm(forms.Form):
    """Form for training new models"""
    
    model_name = forms.CharField(
        max_length=100,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter model name...'
        })
    )
    
    algorithm = forms.ChoiceField(
        choices=[
            ('RandomForest', 'Random Forest'),
            ('LogisticRegression', 'Logistic Regression'),
            ('SVM', 'Support Vector Machine'),
            ('XGBoost', 'XGBoost'),
        ],
        widget=forms.Select(attrs={'class': 'form-control'})
    )
    
    description = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 3,
            'placeholder': 'Model description...'
        })
    )
    
    train_test_split = forms.DecimalField(
        max_digits=3,
        decimal_places=2,
        initial=0.2,
        min_value=0.1,
        max_value=0.5,
        help_text="Proportion of data to use for testing (0.1 to 0.5)",
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'step': '0.05'
        })
    )