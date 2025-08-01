"""
train.py
--------
Titanic Survival Model Training Module

This module provides functions to train, evaluate, and version two types of models for Titanic survival prediction:
- Model A: Ensemble (RandomForest, GradientBoosting, LogisticRegression)
- Model B: Decision Tree (for A/B testing)

Features:
- Data loading, training, evaluation, and model versioning
- Functions for both ensemble and decision tree models
- Saves model artifacts and metadata for reproducibility

Dependencies:
- pandas
- numpy
- scikit-learn
- joblib
- boto3
- io

Usage:
1. To train and version the ensemble model:
   python train.py
   (This will also train and version Model B)
2. To use in Airflow or other scripts, import and call:
   - train_and_evaluate_model, train_survival_model (ensemble)
   - train_and_evaluate_model_b, train_survival_model_b (decision tree)
"""
# Import standard libraries
import os  # For file and path operations
import sys  # For system-specific parameters and functions
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # Add parent directory to sys.path for imports
import joblib  # For saving/loading models
import json  # For reading/writing metadata
import numpy as np  # Numerical operations
import pandas as pd  # Data manipulation
import logging  # Logging for debugging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier  # Ensemble models
from sklearn.linear_model import LogisticRegression  # Logistic regression model
from sklearn.svm import SVC  # Support Vector Classifier (not used in ensemble here)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score  # Evaluation metrics
from sklearn.model_selection import GridSearchCV  # Hyperparameter tuning (not used in main flow)
from sklearn.tree import DecisionTreeClassifier  # Decision tree model
from sklearn.model_selection import StratifiedKFold  # For cross-validation
from imblearn.over_sampling import SMOTE  # For handling class imbalance
from sklearn.preprocessing import StandardScaler  # For feature scaling
import boto3
import io

logger = logging.getLogger(__name__)  # Get logger for this module

S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_MODELS_PREFIX = f'models/'
s3_client = boto3.client('s3')

def train_and_evaluate_model(X_train, y_train, X_test, y_test):
    """
    Train an ensemble model with optimized hyperparameters and evaluate performance.
    
    Args:
        X_train, y_train: Training features and target
        X_test, y_test: Test features and target
    
    Returns:
        Tuple of (trained_model, accuracy, f1_score)
    """
    logger.info(f"Training with enhanced model on features: {X_train.columns.tolist()}")  # Log feature names
    
    # Create base models
    rf = RandomForestClassifier(
        n_estimators=200, 
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42
    )  # Random Forest with specified hyperparameters
    
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        random_state=42
    )  # Gradient Boosting with specified hyperparameters
    
    lr = LogisticRegression(
        C=1.0,
        penalty='l2',
        solver='liblinear',
        class_weight='balanced',
        random_state=42
    )  # Logistic Regression with specified hyperparameters
    
    # Create voting ensemble
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('gb', gb),
            ('lr', lr)
        ],
        voting='soft'
    )  # Voting ensemble (soft voting)
    
    # Train the ensemble model
    logger.info("Training ensemble model...")
    ensemble.fit(X_train, y_train)
    
    # Make predictions
    y_pred = ensemble.predict(X_test)
    y_prob = ensemble.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary')
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    roc_auc = roc_auc_score(y_test, y_prob)
    
    # Log all metrics
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test F1 Score: {f1:.4f}")
    logger.info(f"Test Precision: {precision:.4f}")
    logger.info(f"Test Recall: {recall:.4f}")
    logger.info(f"Test ROC AUC: {roc_auc:.4f}")
    
    return ensemble, accuracy, f1

def save_versioned_model(model, metrics, model_path, version):
    """
    Save model with versioned filename and update metadata to S3.
    """
    logger.info(f"Saving model to S3: {model_path}")
    # Save model to S3
    model_key = S3_MODELS_PREFIX + os.path.basename(model_path)
    with io.BytesIO() as f:
        joblib.dump(model, f)
        f.seek(0)
        s3_client.upload_fileobj(f, S3_BUCKET, model_key)
    # Update metadata in S3
    metadata_key = S3_MODELS_PREFIX + 'model_metadata.json'
    metadata = {}
    try:
        with io.BytesIO() as f:
            s3_client.download_fileobj(S3_BUCKET, metadata_key, f)
            f.seek(0)
            metadata = json.load(f)
    except Exception:
        pass  # If not found, start fresh
    metadata[version] = {
        'model_path': model_key,
        'accuracy': metrics['accuracy'],
        'f1_score': metrics['f1'],
        'timestamp': version
    }
    with io.BytesIO() as f:
        f.write(json.dumps(metadata, indent=2).encode('utf-8'))
        f.seek(0)
        s3_client.upload_fileobj(f, S3_BUCKET, metadata_key)
    logger.info(f"Updated model metadata in S3 at {metadata_key}")

def train_and_evaluate_model_b(X_train, y_train, X_test, y_test):
    """
    Train a simple Decision Tree model and evaluate performance (Model B).
    Args:
        X_train, y_train: Training features and target
        X_test, y_test: Test features and target
    Returns:
        Tuple of (trained_model, accuracy, f1_score)
    """
    logger.info(f"Training Decision Tree model (Model B) on features: {X_train.columns.tolist()}")
    dt = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42
    )  # Decision Tree with specified hyperparameters
    dt.fit(X_train, y_train)  # Train model
    y_pred = dt.predict(X_test)  # Predict on test set
    if hasattr(dt, 'predict_proba'):
        y_prob = dt.predict_proba(X_test)[:, 1]  # Get probabilities if available
    else:
        y_prob = y_pred  # Fallback to predictions
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary')
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    roc_auc = roc_auc_score(y_test, y_prob)
    logger.info(f"[Model B] Test Accuracy: {accuracy:.4f}")
    logger.info(f"[Model B] Test F1 Score: {f1:.4f}")
    logger.info(f"[Model B] Test Precision: {precision:.4f}")
    logger.info(f"[Model B] Test Recall: {recall:.4f}")
    logger.info(f"[Model B] Test ROC AUC: {roc_auc:.4f}")
    return dt, accuracy, f1

def save_versioned_model_b(model, metrics, model_path, version):
    """
    Save Model B (Decision Tree) with versioned filename and update metadata to S3.
    """
    logger.info(f"Saving Model B to S3: {model_path}")
    model_key = S3_MODELS_PREFIX + os.path.basename(model_path)
    with io.BytesIO() as f:
        joblib.dump(model, f)
        f.seek(0)
        s3_client.upload_fileobj(f, S3_BUCKET, model_key)
    metadata_key = S3_MODELS_PREFIX + 'model_b_metadata.json'
    metadata = {}
    try:
        with io.BytesIO() as f:
            s3_client.download_fileobj(S3_BUCKET, metadata_key, f)
            f.seek(0)
            metadata = json.load(f)
    except Exception:
        pass
    metadata[version] = {
        'model_path': model_key,
        'accuracy': metrics['accuracy'],
        'f1_score': metrics['f1'],
        'timestamp': version
    }
    with io.BytesIO() as f:
        f.write(json.dumps(metadata, indent=2).encode('utf-8'))
        f.seek(0)
        s3_client.upload_fileobj(f, S3_BUCKET, metadata_key)
    logger.info(f"Updated Model B metadata in S3 at {metadata_key}")

def cross_validate_model(df, model_type='ensemble', k=5):
    """
    Perform k-fold cross-validation using the specified model type.
    Args:
        df: Preprocessed DataFrame (with 'survived' column)
        model_type: 'ensemble' or 'decision_tree'
        k: Number of folds
    Returns:
        Dict with average metrics across folds
    """
    X = df.drop('survived', axis=1)
    y = df['survived']
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    metrics = {'accuracy': [], 'f1': []}
    all_preds = []  # To store all predictions for logging

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Scale numerical features
        numerical_cols = X_train.select_dtypes(include=['float64', 'int64']).columns
        scaler = StandardScaler()
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

        # Apply SMOTE to training data
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        if model_type == 'ensemble':
            model, acc, f1 = train_and_evaluate_model(X_train_res, y_train_res, X_test, y_test)
            model_version = 'ensemble'
        else:
            model, acc, f1 = train_and_evaluate_model_b(X_train_res, y_train_res, X_test, y_test)
            model_version = 'decision_tree'

        metrics['accuracy'].append(acc)
        metrics['f1'].append(f1)

        # Log predictions for this fold
        y_pred = model.predict(X_test)
        for i, idx in enumerate(X_test.index):
            row = {
                'fold': fold,
                'request_id': idx,
                'model_version': model_version,
                'prediction': y_pred[i]
            }
            # Add all features for this sample
            for col in X_test.columns:
                row[col] = X_test.iloc[i][col]
            all_preds.append(row)

    S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'  
    # Save all predictions to CSV
    preds_df = pd.DataFrame(all_preds)
    preds_df.to_csv(S3_PREFIX + 'predictions.csv', index=False)

    avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
    print(f"Average metrics over {k} folds for {model_type}: {avg_metrics}")
    return avg_metrics