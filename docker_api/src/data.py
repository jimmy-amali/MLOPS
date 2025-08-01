"""
data.py
-------
Titanic Data Loading, Preprocessing, and Feature Engineering Module

This module provides functions for:
- Loading raw Titanic data from CSV
- Cleaning and preprocessing data
- Feature engineering (family, fare, age, interaction features, etc.)
- Splitting and balancing data (train/test split, scaling, SMOTE)

Features:
- Handles non-standard column names and missing values
- Produces train/test sets ready for model training
- Used by both the API and training scripts

Dependencies:
- pandas
- numpy
- scikit-learn
- imbalanced-learn

Usage:
- Import and use:
    from src.data import load_titanic_data
    X_train, y_train, X_test, y_test, df = load_titanic_data('data/raw/train.csv')
- Used internally by train.py and api.py
"""

import pandas as pd  # Data manipulation
import numpy as np  # Numerical operations
import logging  # Logging for debugging
from sklearn.model_selection import train_test_split  # For splitting data
from imblearn.over_sampling import SMOTE  # For handling class imbalance
from sklearn.preprocessing import StandardScaler  # For feature scaling
import os

logger = logging.getLogger(__name__)  # Get logger for this module

S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'

def load_raw_data(file_path=None):
    """
    Load raw Titanic data from CSV.
    
    Args:
        file_path: Optional path to train_split.csv. If not provided, uses default path.
    
    Returns:
        DataFrame with raw data
    """
    if file_path is None:
        file_path = S3_PREFIX + 'train_split.csv'  # Default S3 path if not provided
    logger.info(f"Reading CSV from {file_path}")  # Log file path
    df = pd.read_csv(file_path)  # Read CSV file from S3
    logger.info(f"Loaded raw data columns: {df.columns.tolist()}")  # Log columns
    
    # Check for expected columns with different case or naming
    if '2urvived' in df.columns and 'Survived' not in df.columns:
        logger.info("Found '2urvived' column, will be renamed to 'survived'")
    if 'sibsp' in df.columns and 'SibSp' not in df.columns:
        logger.info("Found 'sibsp' column (lowercase)")
        
    return df  # Return raw DataFrame

def preprocess_data(df):
    """
    Clean data and apply feature engineering.
    
    Args:
        df: Raw DataFrame
    
    Returns:
        Preprocessed DataFrame
    """
    logger.info(f"Starting data preprocessing with columns: {df.columns.tolist()}")  # Log columns
    
    # Normalize column names (handle case sensitivity)
    df.columns = [col.lower() for col in df.columns]  # Lowercase all column names
    
    # Rename columns if needed
    column_mapping = {
        'sibsp': 'sibsp',
        'parch': 'parch',
        '2urvived': 'survived'
    }
    df = df.rename(columns=column_mapping)  # Rename columns
    
    # Check for required columns
    required_columns = ['sibsp', 'parch', 'age', 'fare', 'sex', 'embarked', 'pclass']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        raise KeyError(f"Missing required columns: {missing_columns}")
    
    # Clean data
    df = df.copy()  # Ensure we work on a copy
    df['age'] = df['age'].fillna(df['age'].median())  # Fill missing age
    df['fare'] = df['fare'].fillna(df['fare'].median())  # Fill missing fare
    df['embarked'] = df['embarked'].astype(str).fillna('s')  # Ensure string type for embarked
    
    # find the median  of the numerical columns and replace the empty values with the median values
    # default port of embarkation for any record that is empty to "Southampton"

    
    # Enhanced feature engineering
    
    # Family features
    df['familysize'] = df['sibsp'] + df['parch'] + 1  # Family size + yourself
    df['is_alone'] = (df['familysize'] == 1).astype(int)  # Is alone flag
    df['family_survival_rate'] = df['familysize'] / (df['familysize'] + 1)  
    # Proxy for family survival chance (family_size/familysize plus Division by zero (if familysize is ever 0).)
    
    # Fare features
    df['fareperperson'] = df['fare'] / df['familysize']  # Fare per person
    df['fare_bin'] = pd.qcut(df['fare'], 4, labels=False)  # Quartile binning
    df['fare_is_high'] = (df['fare'] > df['fare'].quantile(0.75)).astype(int)  # High fare flag
    
    # Age features
    df['is_child'] = (df['age'] < 16).astype(int)  # Is child flag
    df['is_elderly'] = (df['age'] > 60).astype(int)  # Is elderly flag
    df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=False)  # Age binning
    
    # Interaction features
    df['family_with_child'] = ((df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)  # Family with child flag
    df['woman_with_child'] = ((df['sex'] == 1) & (df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)  # Woman with child flag
    
    # Handle sex column - check if it's already numeric
    if df['sex'].dtype == 'object':
        df['sex'] = df['sex'].map({'male': 0, 'female': 1})  # Encode sex
    
    # One-hot encode categorical variables
    df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)  # One-hot encoding
    
    # Drop irrelevant columns
    columns_to_drop = ['passengerid', 'name', 'ticket', 'cabin']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])  # Drop if present
    
    logger.info(f"Preprocessed columns: {df.columns.tolist()}")  # Log columns
    return df  # Return preprocessed DataFrame

def split_and_balance_data(df):
    """
    Split data into train/test sets, scale features, and apply SMOTE to training data.
    
    Args:
        df: Preprocessed DataFrame with labels
    
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    logger.info(f"Starting data split and balancing with columns: {df.columns.tolist()}")  # Log columns
    
    # Check for survived column
    if 'survived' not in df.columns:
        logger.error("Missing 'survived' column in DataFrame")
        raise KeyError("Missing 'survived' column")
    
    # Separate features and target
    X = df.drop('survived', axis=1)  # Features
    y = df['survived']  # Target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )  # Stratified split
    
    # Scale numerical features
    numerical_cols = X_train.select_dtypes(include=['float64', 'int64']).columns  # Numeric columns
    scaler = StandardScaler()  # Scaler instance
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])  # Fit and transform train
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])  # Transform test
    
    # Apply SMOTE to training data
    smote = SMOTE(random_state=42)  # SMOTE instance
    X_train, y_train = smote.fit_resample(X_train, y_train)  # Resample
    
    logger.info(f"Post-SMOTE training shapes: X_train={X_train.shape}, y_train={y_train.shape}")  # Log shapes
    return X_train, y_train, X_test, y_test  # Return splits

def load_titanic_data(file_path):
    """
    Legacy wrapper for compatibility with existing code (e.g., API).
    
    Args:
        file_path: Path to train.csv
    
    Returns:
        Tuple (X_train, y_train, X_test, y_test, df)
    """
    df = load_raw_data(file_path)  # Load raw data
    preprocessed_df = preprocess_data(df)  # Preprocess
    X_train, y_train, X_test, y_test = split_and_balance_data(preprocessed_df)  # Split and balance
    return X_train, y_train, X_test, y_test, preprocessed_df  # Return all