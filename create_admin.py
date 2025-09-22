#!/usr/bin/env python
import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jobguard_pro.settings')
django.setup()

from django.contrib.auth.models import User

# Check if admin user already exists
if User.objects.filter(username='admin').exists():
    print("Admin user already exists!")
    admin_user = User.objects.get(username='admin')
    print(f"Username: {admin_user.username}")
    print(f"Email: {admin_user.email}")
    print("Updating password to 'admin123'")
    admin_user.set_password('admin123')
    admin_user.save()
    print("Password updated successfully!")
else:
    # Create admin user
    admin_user = User.objects.create_superuser(
        username='admin',
        email='admin@jobguard.com',
        password='admin123'
    )
    print("Admin user created successfully!")
    print(f"Username: {admin_user.username}")
    print(f"Email: {admin_user.email}")
    print("Password: admin123")

print("\n" + "="*50)
print("LOGIN CREDENTIALS:")
print("Username: admin")
print("Password: admin123")
print("="*50)