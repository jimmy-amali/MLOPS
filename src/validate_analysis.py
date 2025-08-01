"""
validate_analysis.py
-------------------
A/B Test Model Evaluation Script

This script compares the performance of two models (model_a and model_b) using predictions logged in predictions.csv and ground truth labels in groundtruth.csv.

Features:
- Joins predictions and ground truth on request_id
- Computes accuracy, F1, precision, and recall for each model
- Prints a summary table and highlights which model is best for each metric
- Generates a bar chart (ab_test_results.png) comparing the models visually

Dependencies:
- pandas
- scikit-learn
- matplotlib

Usage:
1. Ensure predictions.csv and groundtruth.csv are up to date in data/raw/
2. Run this script from the project root or src directory:
   python validate_analysis.py
3. View the printed results and open ab_test_results.png for the chart
"""

import pandas as pd  # Data manipulation
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # Metrics
import matplotlib.pyplot as plt  # Plotting
import os

S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'

# Load ground truth and predictions
# (Make sure the paths are correct relative to where you run the script)
gt = pd.read_csv(S3_PREFIX + 'groundtruth.csv')  # Load ground truth CSV from S3
preds = pd.read_csv(S3_PREFIX + 'predictions.csv')  # Load predictions CSV from S3

# Join predictions and ground truth on request_id
merged = pd.merge(preds, gt, on='request_id', how='inner')  # Merge on request_id

# Use the full model_version for grouping
merged['model'] = merged['model_version']  # Add model column for grouping

results = {}  # Dictionary to store results
# Calculate metrics for each unique model_version
for model in merged['model'].unique():
    df = merged[merged['model'] == model]  # Filter for this model
    if len(df) == 0:
        continue  # Skip if no data
    acc = accuracy_score(df['Survived'], df['prediction'])  # Accuracy
    f1 = f1_score(df['Survived'], df['prediction'])  # F1 score
    precision = precision_score(df['Survived'], df['prediction'])  # Precision
    recall = recall_score(df['Survived'], df['prediction'])  # Recall
    results[model] = {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'n': len(df)
    }

# Find the best model by accuracy
if results:
    best_model = max(results, key=lambda m: results[m]['accuracy'])  # Model with highest accuracy
    print(f"Best model by accuracy: {best_model}")
else:
    print("No results to evaluate.")

# --- Plotting ---
# Generate a bar chart comparing the two models
if len(results) == 2:
    metrics = ['accuracy', 'f1', 'precision', 'recall']  # Metrics to plot
    model_names = list(results.keys())  # Model names
    values = [[results[m][metric] for metric in metrics] for m in model_names]  # Values for each model
    values = list(map(list, zip(*values)))  # Transpose for plotting
    x = range(len(metrics))  # X positions
    width = 0.35  # Bar width
    fig, ax = plt.subplots(figsize=(8, 5))  # Create figure
    ax.bar([i - width/2 for i in x], [v[0] for v in values], width, label=model_names[0])  # Bar for model 1
    ax.bar([i + width/2 for i in x], [v[1] for v in values], width, label=model_names[1])  # Bar for model 2
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'F1', 'Precision', 'Recall'])  # X labels
    ax.set_ylim(0, 1)  # Y axis limit
    ax.set_ylabel('Score')  # Y label
    ax.set_title('A/B Test Model Comparison')  # Title
    ax.legend()  # Legend
    plt.tight_layout()  # Layout
    plt.savefig('ab_test_results.png')  # Save figure
    print("Bar chart saved as ab_test_results.png") 