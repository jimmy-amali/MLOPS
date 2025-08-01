"""
create_ground_truth.py
---------------------
Generate groundtruth.csv from the Titanic train.csv file.

This script extracts the relevant columns from train.csv and renames them to match the schema used in predictions.csv for A/B test evaluation.

Features:
- Reads train.csv from data/raw/
- Extracts: Passengerid, Survived, Age, Fare, Sex, SibSp, Parch, Pclass, Embarked
- Renames columns to: request_id, Survived, Age, Fare, Sex, SibSp, Parch, Pclass, Embarked
- Outputs groundtruth.csv in data/raw/

Dependencies:
- pandas

Usage:
1. Run this script from the project root or src directory:
   python create_ground_truth.py
2. It will overwrite data/raw/groundtruth.csv with the correct data
"""

import pandas as pd  # Data manipulation
import os  # For file and path operations

# Get S3 bucket from environment
S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'

# Compute the path to train.csv in S3
csv_path = S3_PREFIX + 'train.csv'  # S3 path to train.csv

# Load the train.csv
df = pd.read_csv(csv_path)  # Read CSV file from S3

# Select and rename the relevant columns
groundtruth = pd.DataFrame({
    'request_id': df['PassengerId'],  # Use PassengerId as request_id
    'Survived': df['Survived'],
    'Age': df['Age'],
    'Fare': df['Fare'],
    'Sex': df['Sex'],
    'sibsp': df['SibSp'],
    'Parch': df['Parch'],
    'Pclass': df['Pclass'],
    'Embarked': df['Embarked']
})

groundtruth.to_csv(S3_PREFIX + 'groundtruth.csv', index=False)
print("groundtruth.csv created successfully in S3!")