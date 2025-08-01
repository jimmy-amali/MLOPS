"""
Titanic Survival Prediction API (Production)

This API serves predictions for Titanic passenger survival using the model tagged as 'production' in MLflow.
Dynamically identifies the 'production' model by querying MLflow for registered models.

Features:
- Queries MLflow at startup to load the model with the 'production' alias.
- /predict_survival: Accepts passenger features, logs prediction to predictions.csv, and returns the result.
- /submit_ground_truth: Logs ground truth to ground_truth.csv for evaluation.
- /health: Health check endpoint.
- /model_info: Returns metadata about the loaded model.

Dependencies:
- fastapi
- uvicorn
- pandas
- mlflow
- mlflow.sklearn
- boto3
- s3fs

Usage:
1. Set environment variables: AWS_S3_BUCKET, MLFLOW_TRACKING_URI, AWS credentials.
2. Start the API: python api_prod.py
3. Access the docs at http://localhost:8000/docs
4. POST to /predict_survival with passenger data to get a prediction.

Prerequisites:
- A model must be tagged as 'production' in MLflow (via promote_best_model DAG).
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import traceback
from fastapi import FastAPI, HTTPException
import uvicorn
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import logging
from src.data import load_titanic_data
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Titanic Survival Pipeline - Production")

# Environment variables
mlflow_endpoint = os.environ.get("MLFLOW_TRACKING_URI")
mlflow.set_tracking_uri(mlflow_endpoint)
S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
S3_PREFIX = f's3://{S3_BUCKET}/data/raw/'

# MLflow client
client = MlflowClient()

def find_production_model():
    """Query MLflow for registered models and return the one with 'production' alias."""
    model_names = ["TitanicEnsembleModel", "TitanicRandomForestModel"]
    for model_name in model_names:
        try:
            production_var="production"
            version = client.get_model_version_by_alias(model_name, production_var).version
            model = mlflow.sklearn.load_model(f"models:/{model_name}@{production_var}")
            logger.info(f"Loaded {model_name} version {version} with alias 'production'")
            return model, model_name, version
        except mlflow.exceptions.MlflowException as e:
            if "RESOURCE_DOES_NOT_EXIST" in str(e) or "No ModelVersion with alias" in str(e):
                logger.info(f"No 'production' alias found for {model_name}")
                continue
            else:
                logger.error(f"Error checking {model_name}: {e}")
                raise
    logger.error("No model with 'production' alias found in MLflow")
    return None, None, None

# Load production model
model, model_name, model_version = find_production_model()
if model is None:
    logger.error("API startup failed: No production model available")
else:
    logger.info(f"Production model loaded: {model_name}, version: {model_version}")

# Load expected features
_, _, _, _, sample_df = load_titanic_data(S3_PREFIX + 'train.csv')
EXPECTED_FEATURES = sample_df.drop('survived', axis=1).columns.tolist()
logger.info(f"Expected features: {EXPECTED_FEATURES}")

@app.post("/predict_survival")
async def predict_survival(input: dict):
    """Predict survival for a passenger using the production model and log to S3."""
    if model is None:
        raise HTTPException(status_code=503, detail="Production model not loaded. Check MLflow registry.")
    try:
        # Generate UUID
        request_uuid = input.get("uuid", str(uuid.uuid4()))
        user_id = input.get("user_id")
        # Prepare input DataFrame
        df = pd.DataFrame([{
            'age': input.get("Age"),
            'fare': input.get("Fare"),
            'sex': input.get("Sex"),
            'sibsp': input.get("SibSp"),
            'parch': input.get("Parch"),
            'pclass': input.get("Pclass"),
            'embarked': input.get("Embarked", 'S')
        }])
        # Preprocess input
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
        df['embarked'] = df['embarked'].astype(str).str.lower()
        df['pclass'] = df['pclass'].astype(str)
        df = pd.get_dummies(df, columns=['embarked', 'pclass'], drop_first=True)
        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0
        df = df[EXPECTED_FEATURES]
        # Predict
        prediction = int(model.predict(df)[0])
        model_id = f"{model_name}:v{model_version}"
        # Log prediction to S3
        pred_row = {
            'uuid': request_uuid,
            'user_id': user_id,
            'model_id': model_id,
            'prediction': prediction
        }
        pred_file = S3_PREFIX + 'predictions.csv'
        pred_df = pd.DataFrame([pred_row])
        try:
            import s3fs
            fs = s3fs.S3FileSystem()
            if fs.exists(pred_file):
                with fs.open(pred_file, 'a') as f:
                    pred_df.to_csv(f, header=False, index=False)
            else:
                with fs.open(pred_file, 'w') as f:
                    pred_df.to_csv(f, header=True, index=False)
        except Exception as e:
            logger.error(f"Failed to log prediction to S3: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to log prediction: {e}")
        return {"uuid": request_uuid, "user_id": user_id, "model_version": model_id, "prediction": prediction}
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/submit_ground_truth")
async def submit_ground_truth(input: dict):
    """Log ground truth to S3 based on user feedback."""
    uuid_val = input.get("uuid")
    feedback = input.get("feedback")
    if not uuid_val or feedback is None:
        raise HTTPException(status_code=400, detail="Both 'uuid' and 'feedback' are required.")
    pred_file = S3_PREFIX + 'predictions.csv'
    gt_file = S3_PREFIX + 'ground_truth.csv'
    try:
        import s3fs
        fs = s3fs.S3FileSystem()
        if not fs.exists(pred_file):
            raise HTTPException(status_code=404, detail="Predictions file not found in S3.")
        with fs.open(pred_file, 'r') as f:
            pred_df = pd.read_csv(f)
        pred_row = pred_df[pred_df['uuid'] == uuid_val]
        if pred_row.empty:
            raise HTTPException(status_code=404, detail="Prediction not found for this uuid.")
        prediction = int(pred_row.iloc[-1]['prediction'])
        ground_truth = prediction if int(feedback) == 1 else 1 - prediction
        gt_row = {'uuid': uuid_val, 'feedback': ground_truth}
        if fs.exists(gt_file):
            with fs.open(gt_file, 'r') as f:
                gt_df = pd.read_csv(f)
            if (gt_df['uuid'] == uuid_val).any():
                gt_df.loc[gt_df['uuid'] == uuid_val, 'feedback'] = ground_truth
            else:
                gt_df = pd.concat([gt_df, pd.DataFrame([gt_row])], ignore_index=True)
        else:
            gt_df = pd.DataFrame([gt_row])
        gt_df = gt_df.drop_duplicates(subset=['uuid'], keep='last')
        with fs.open(gt_file, 'w') as f:
            gt_df.to_csv(f, header=True, index=False)
        return {"status": "success", "uuid": uuid_val, "feedback": ground_truth}
    except Exception as e:
        logger.error(f"Failed to log ground truth to S3: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to log ground truth: {e}")

@app.post("/reload_model")
async def reload_model():
    """
    Reload the model tagged with 'production' alias from MLflow without restarting the service.
    Significance: Enables dynamic updates to the production model when promote_best_model DAG
    reassigns the 'production' alias (e.g., after promotion or rollback), ensuring the API serves
    the latest validated model without downtime, supporting a fully autonomous MLOps pipeline.
    """
    global model, model_name, model_version
    new_model, new_model_name, new_model_version = find_production_model()
    if new_model is None:
        raise HTTPException(status_code=503, detail="No production model found")
    model, model_name, model_version = new_model, new_model_name, new_model_version
    return {"status": "success", "model_name": model_name, "version": model_version}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.get("/model_info")
async def model_info():
    """Return metadata about the loaded production model."""
    return {"model_name": model_name, "version": model_version}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)