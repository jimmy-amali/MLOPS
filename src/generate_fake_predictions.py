"""
generate_fake_predictions.py
---------------------------
Generate a batch of fake A/B test prediction data for predictions.csv.

This script simulates predictions from two models (model_a and model_b) with random plausible Titanic feature values.

Features:
- Randomly assigns request_id (1-1309) and alternates between model_a and model_b
- Generates random predictions and feature values
- Outputs a predictions.csv file in data/raw/ for use in A/B test analysis

Dependencies:
- pandas
- numpy

Usage:
1. Run this script from the project root or src directory:
   python generate_fake_predictions.py
2. It will overwrite data/raw/predictions.csv with 1000 rows of fake data
"""

import pandas as pd  # Data manipulation
import numpy as np  # Numerical operations
import random  # For random number generation
import os

# Number of fake predictions to generate
N = 1000  # Set number of rows

# Set random seed for reproducibility
random.seed(42)  # Python random seed
np.random.seed(42)  # Numpy random seed

# Generate random request_ids (simulate real ones from 1 to 1309)
request_ids = np.random.choice(range(1, 1310), size=N, replace=False)  # Unique request IDs

rows = []  # List to store rows
for rid in request_ids:
    # Alternate models for A/B
    if rid % 2 == 1:
        model_version = "model_a:2025-06-20T08:25:00"  # Odd IDs: model_a
    else:
        model_version = "model_b:2025-06-20T08:25:00"  # Even IDs: model_b
    # Random prediction (0 or 1)
    prediction = np.random.randint(0, 2)  # Random 0 or 1
    # Random features (within plausible Titanic ranges)
    age = np.random.randint(1, 80)         # Age between 1 and 79
    fare = round(np.random.uniform(5, 100), 2)  # Fare between 5 and 100
    sex = np.random.randint(0, 2)          # 0=male, 1=female
    sibsp = np.random.randint(0, 5)        # 0-4 siblings/spouses
    parch = np.random.randint(0, 5)        # 0-4 parents/children
    pclass = np.random.randint(1, 4)       # 1, 2, or 3
    embarked = np.random.randint(0, 3)     # 0=C, 1=Q, 2=S
    rows.append({
        "request_id": rid,
        "model_version": model_version,
        "prediction": prediction,
        "Age": age,
        "Fare": fare,
        "Sex": sex,
        "sibsp": sibsp,
        "Parch": parch,
        "Pclass": pclass,
        "Embarked": embarked
    })

# Create DataFrame and save to CSV
df = pd.DataFrame(rows)  # Create DataFrame

S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'
df.to_csv(S3_PREFIX + 'predictions.csv', index=False)  # Save to S3
print(f"Fake predictions.csv generated with {N} rows and saved to S3.")  # Print success message 