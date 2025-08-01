"""
 curl -X POST "http://localhost:8002/predict_survival" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 20,
    "Fare": 80,
    "Sex": "male",
    "SibSp": 1,
    "Parch": 0,
    "Pclass": 2,
    "Embarked": "Q"
  }'
api.py
requires boto3 for loading models from s3
------

Titanic Survival Prediction API (FastAPI)

This API serves predictions for Titanic passenger survival using two models (A/B testing):
- Model A: Ensemble (RandomForest, GradientBoosting, LogisticRegression)
- Model B: Decision Tree

Features:
- Loads the latest version of both models at startup
- /predict_survival endpoint: Accepts passenger features, randomly assigns a request_id (or uses provided), routes to model A or B based on odd/even request_id, logs prediction to predictions.csv, and returns the result
- Health check endpoint

Dependencies:
- fastapi
- uvicorn
- pandas
- joblib
- scikit-learn
- mlflow
- mlflow.sklearn
-boto3

Usage:
1. Start the API:
   python api.py
2. Access the docs at http://localhost:8000/docs
3. POST to /predict_survival with passenger data to get a prediction and log it for A/B testing

IMPORTANT:
- Before running the API, you must train and version at least one model.
- Run either:
    python train.py
  or execute the Airflow pipeline to generate models in the models/ directory.
"""
# Import standard libraries
import os  # For file and path operations
import sys  # For system-specific parameters and functions
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # Add parent directory to sys.path for imports

import traceback  # For printing stack traces in error handling
import glob  # For file pattern matching
from fastapi import FastAPI, HTTPException, Body  # FastAPI framework and request/response handling
import uvicorn  # ASGI server for running FastAPI
import pandas as pd  # Data manipulation
import joblib  # Model serialization/deserialization
import json  # JSON operations
import logging  # Logging for debugging
from src.data import load_titanic_data  # Custom data loading ffunction
import random  # For random number generation
import mlflow  # MLflow for model management
import mlflow.sklearn  # MLflow scikit-learn integration
from mlflow.tracking import MlflowClient  # MLflow client for model registry
import uuid

# Configure logging for debugging
logging.basicConfig(level=logging.INFO)  # Set logging level to INFO
logger = logging.getLogger(__name__)  # Get logger for this module

app = FastAPI(title="Titanic Survival Pipeline")  # Create FastAPI app instance

mlflow_endpoint=os.environ.get("MLFLOW_TRACKING_URI")
# mlflow_endpoint='http://127.0.0.1:600'
print("mlflow_endpoint: " + mlflow_endpoint)
# Set MLflow tracking URI from environment or default
mlflow.set_tracking_uri(mlflow_endpoint)  # Set MLflow tracking URI

# must come only after setting the tracking urI
client = MlflowClient()  # Create MLflow client instance

S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
print('My Bucket '+str(S3_BUCKET))
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'

MODEL_NAME = os.environ.get("MODEL_NAME", "Unknown")

def load_model_by_alias(model_name, alias):
    print("hmm")
    """
    Load a model from MLflow Model Registry by alias (e.g., 'staging').
    Returns the model and its version.
    """
    try:
        version = client.get_model_version_by_alias(model_name, alias).version  # Get version by alias
        model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")  # Load model from registry
        logger.info(f"Loaded {model_name} version {version} with alias '{alias}'")
        return model, version
    except Exception as e:
        logger.error(f"Could not load {model_name} with alias '{alias}': {e}")
        return None, None

model_a_name = "TitanicEnsembleModel"  # Name for Model A in registry
model_b_name = "TitanicRandomForestModel"  # Name for Model B in registry

model_a, model_a_version = load_model_by_alias(model_a_name, "staging")  # Load Model A
model_b, model_b_version = load_model_by_alias(model_b_name, "staging")  # Load Model B
print('ok, ei')
print(model_a, model_a_version)
print(model_b, model_b_version)

# Load expected features for prediction
# _, _, _, _, sample_df = load_titanic_data('data/raw/train.csv')
# Load expected features for prediction
_, _, _, _, sample_df = load_titanic_data(S3_PREFIX + 'train.csv')  # Load sample data for feature alignment

EXPECTED_FEATURES = sample_df.drop('survived', axis=1).columns.tolist()  # List of expected features for model input
logger.info(f"Expected features: {EXPECTED_FEATURES}")  # Log expected features

@app.post("/predict_survival")
async def predict_survival(input: dict):
    print("ok")
    """
    Predict survival probability for a passenger using A/B testing.
    - Randomly assigns a request_id (1-1309) if not provided.
    - Odd request_id: Model A; Even: Model B.
    - Logs prediction to predictions.csv.
    """
    if model_a is None or model_b is None:
        raise HTTPException(status_code=503, detail="Model(s) not loaded. Please check MLflow registry and alias.")  # Return error if models not loaded
    try:
        # Use provided uuid or generate one
        request_uuid = input.get("uuid")
        if request_uuid is None:
            request_uuid = str(uuid.uuid4())
        # Prepare input DataFrame
        df = pd.DataFrame([{
            'age': input.get("Age"),
            'fare': input.get("Fare"),
            'sex': input.get("Sex"),
            'sibsp': input.get("SibSp"),
            'parch': input.get("Parch"),
            'pclass': input.get("Pclass"),
            'embarked': input.get("Embarked", 'S')
        }])  # Create DataFrame from input
        # Fill missing values (avoid inplace warning)
        df['age'] = df['age'].fillna(df['age'].median())  # Fill missing age
        df['fare'] = df['fare'].fillna(df['fare'].median())  # Fill missing fare
        df['sex'] = df['sex'].map({0: 0, 1: 1, 'male': 0, 'female': 1})  # Encode sex
        # Save integer-encoded sex for logging
        sex_int = int(df['sex'].iloc[0]) if not pd.isnull(df['sex'].iloc[0]) else None  # Save sex as int
        # Feature engineering
        df['familysize'] = df['sibsp'] + df['parch'] + 1  # Family size
        df['is_alone'] = (df['familysize'] == 1).astype(int)  # Is alone flag
        df['family_survival_rate'] = df['familysize'] / (df['familysize'] + 1)  # Family survival rate proxy
        df['fareperperson'] = df['fare'] / df['familysize']  # Fare per person
        df['fare_is_high'] = (df['fare'] > 75).astype(int)  # High fare flag
        df['is_child'] = (df['age'] < 16).astype(int)  # Is child flag
        df['is_elderly'] = (df['age'] > 60).astype(int)  # Is elderly flag
        df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=False).astype(int)  # Age binning
        df['family_with_child'] = ((df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)  # Family with child flag
        df['woman_with_child'] = ((df['sex'] == 1) & (df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)  # Woman with child flag
        # Save original embarked for logging
        embarked_raw = str(input.get("Embarked", 'S')).upper()  # Get embarked value as string
        # Map embarked to integer for logging
        embarked_map = {'C': 0, 'Q': 1, 'S': 2, 0: 0, 1: 1, 2: 2}  # Embarked mapping
        embarked_int = embarked_map.get(embarked_raw, 2)  # Default to 'S' if unknown
        # Ensure lowercase and string for one-hot encoding to match training
        df['embarked'] = df['embarked'].astype(str).str.lower()
        df['pclass'] = df['pclass'].astype(str)
        df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)  # One-hot encode categorical
        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0  # Add missing columns as zeros
        df = df[EXPECTED_FEATURES]  # Ensure column order
        # Predict only with the model specified by MODEL_NAME
        if MODEL_NAME == "TitanicEnsembleModel":
            user_prediction = int(model_a.predict(df)[0])
            user_model = f"{model_a_name}:v{model_a_version}"
        elif MODEL_NAME == "TitanicRandomForestModel":
            user_prediction = int(model_b.predict(df)[0])
            user_model = f"{model_b_name}:v{model_b_version}"
        else:
            user_prediction = int(model_a.predict(df)[0])
            user_model = f"{model_a_name}:v{model_a_version}"
        # Log only the minimal columns needed for evaluation
        pred_row = {
            'uuid': request_uuid,
            'model_id': user_model,
            'prediction': user_prediction
        }
        pred_file = S3_PREFIX + 'predictions.csv'
        pred_df = pd.DataFrame([pred_row])
        try:
            import s3fs
            fs = s3fs.S3FileSystem()
            with fs.open(pred_file, 'a') as f:
                pred_df.to_csv(f, header=False, index=False)
        except Exception as e:
            logger.error(f"Failed to log prediction to S3: {e}")
            raise
        return {"uuid": request_uuid, "model_version": user_model, "prediction": user_prediction}  # Return result
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")  # Log error
        traceback.print_exc()  # Print stack trace
        raise HTTPException(status_code=400, detail=str(e))  # Return error

@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify API is running.
    
    Returns:
        JSON with status
    """
    return {"status": "healthy"}  # Return healthy status

@app.post("/predict_survival_batch")
async def predict_survival_batch(inputs: list = Body(...)):
    """
    Batch prediction endpoint. Accepts a list of passenger feature dicts and returns predictions for all.
    """
    results = []  # List to store results
    for input in inputs:
        try:
            request_id = input.get("request_id")
            if request_id is None:
                request_id = random.randint(1, 1309)
            else:
                request_id = int(request_id)
            df = pd.DataFrame([{ 'age': input.get("Age"), 'fare': input.get("Fare"), 'sex': input.get("Sex"), 'sibsp': input.get("SibSp"), 'parch': input.get("Parch"), 'pclass': input.get("Pclass"), 'embarked': input.get("Embarked", 'S') }])
            df['age'] = df['age'].fillna(df['age'].median())
            df['fare'] = df['fare'].fillna(df['fare'].median())
            df['sex'] = df['sex'].map({0: 0, 1: 1, 'male': 0, 'female': 1})
            sex_int = int(df['sex'].iloc[0]) if not pd.isnull(df['sex'].iloc[0]) else None
            df['familysize'] = df['sibsp'] + df['parch'] + 1
            df['is_alone'] = (df['familysize'] == 1).astype(int)
            df['family_survival_rate'] = df['familysize'] / (df['familysize'] + 1)
            df['fareperperson'] = df['fare'] / df['familysize']
            df['fare_is_high'] = (df['fare'] > 75).astype(int)
            df['is_child'] = (df['age'] < 16).astype(int)
            df['is_elderly'] = (df['age'] > 60).astype(int)
            df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=False).astype(int)
            df['family_with_child'] = ((df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
            df['woman_with_child'] = ((df['sex'] == 1) & (df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
            embarked_raw = str(input.get("Embarked", 'S')).upper()
            embarked_map = {'C': 0, 'Q': 1, 'S': 2, 0: 0, 1: 1, 2: 2}
            embarked_int = embarked_map.get(embarked_raw, 2)
            df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)
            for col in EXPECTED_FEATURES:
                if col not in df.columns:
                    df[col] = 0
            df = df[EXPECTED_FEATURES]
            pred_a = int(model_a.predict(df)[0])
            pred_b = int(model_b.predict(df)[0])
            if request_id % 2 == 1:
                user_prediction = pred_a
                user_model = f"{model_a_name}:v{model_a_version}"
            else:
                user_prediction = pred_b
                user_model = f"{model_b_name}:v{model_b_version}"
            results.append({
                "request_id": request_id,
                "user_model": user_model,
                "user_prediction": user_prediction,
                "model_a_version": model_a_version,
                "model_a_prediction": pred_a,
                "model_b_version": model_b_version,
                "model_b_prediction": pred_b
            })
        except Exception as e:
            results.append({"error": str(e), "input": input})
    return results  # Return batch results

@app.post("/predict_with_all_models")
async def predict_with_all_models(input: dict):
    """
    For a single input, return predictions from both models (and their versions).
    """
    try:
        if model_a is None or model_b is None:
            raise HTTPException(status_code=503, detail="Model(s) not loaded. Please check MLflow registry and alias.")
        df = pd.DataFrame([{ 'age': input.get("Age"), 'fare': input.get("Fare"), 'sex': input.get("Sex"), 'sibsp': input.get("SibSp"), 'parch': input.get("Parch"), 'pclass': input.get("Pclass"), 'embarked': input.get("Embarked", 'S') }])
        df['age'] = df['age'].fillna(df['age'].median())
        df['fare'] = df['fare'].fillna(df['fare'].median())
        df['sex'] = df['sex'].map({0: 0, 1: 1, 'male': 0, 'female': 1})
        df['familysize'] = df['sibsp'] + df['parch'] + 1
        df['is_alone'] = (df['familysize'] == 1).astype(int)
        df['family_survival_rate'] = df['familysize'] / (df['familysize'] + 1)
        df['fareperperson'] = df['fare'] / df['familysize']
        df['fare_is_high'] = (df['fare'] > 75).astype(int)
        df['is_child'] = (df['age'] < 16).astype(int)
        df['is_elderly'] = (df['age'] > 60).astype(int)
        df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=False).astype(int)
        df['family_with_child'] = ((df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
        df['woman_with_child'] = ((df['sex'] == 1) & (df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
        df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)
        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0
        df = df[EXPECTED_FEATURES]
        pred_a = int(model_a.predict(df)[0])
        pred_b = int(model_b.predict(df)[0])
        return {
            "model_a": {"version": model_a_version, "prediction": pred_a},
            "model_b": {"version": model_b_version, "prediction": pred_b}
        }
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model_info")
async def model_info():
    """
    Return metadata about the currently loaded models.
    """
    return {
        "model_a": {"name": model_a_name, "version": model_a_version},
        "model_b": {"name": model_b_name, "version": model_b_version}
    }

@app.post("/predict_survival_by_version")
async def predict_survival_by_version(input: dict):
    """
    Predict using a specified model version or alias. Input must include 'model_name' and 'version_or_alias'.
    """
    try:
        model_name = input.get("model_name")
        version_or_alias = input.get("version_or_alias")
        if not model_name or not version_or_alias:
            raise HTTPException(status_code=400, detail="model_name and version_or_alias are required.")
        model = mlflow.sklearn.load_model(f"models:/{model_name}@{version_or_alias}")
        df = pd.DataFrame([{ 'age': input.get("Age"), 'fare': input.get("Fare"), 'sex': input.get("Sex"), 'sibsp': input.get("SibSp"), 'parch': input.get("Parch"), 'pclass': input.get("Pclass"), 'embarked': input.get("Embarked", 'S') }])
        df['age'] = df['age'].fillna(df['age'].median())
        df['fare'] = df['fare'].fillna(df['fare'].median())
        df['sex'] = df['sex'].map({0: 0, 1: 1, 'male': 0, 'female': 1})
        df['familysize'] = df['sibsp'] + df['parch'] + 1
        df['is_alone'] = (df['familysize'] == 1).astype(int)
        df['family_survival_rate'] = df['familysize'] / (df['familysize'] + 1)
        df['fareperperson'] = df['fare'] / df['familysize']
        df['fare_is_high'] = (df['fare'] > 75).astype(int)
        df['is_child'] = (df['age'] < 16).astype(int)
        df['is_elderly'] = (df['age'] > 60).astype(int)
        df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=False).astype(int)
        df['family_with_child'] = ((df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
        df['woman_with_child'] = ((df['sex'] == 1) & (df['is_child'] == 1) & (df['familysize'] > 1)).astype(int)
        df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)
        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0
        df = df[EXPECTED_FEATURES]
        prediction = int(model.predict(df)[0])
        return {"model_name": model_name, "version_or_alias": version_or_alias, "prediction": prediction}
    except Exception as e:
        logger.error(f"Prediction by version failed: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/hello")
async def hello():
    return {"message": f"Hello from {MODEL_NAME}"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)  # Run FastAPI app with Uvicorn