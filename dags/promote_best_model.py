from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime
import pandas as pd
import boto3
import mlflow
from mlflow.tracking import MlflowClient
import mlflow.exceptions

S3_BUCKET = 'jimmy-mlops-demo-bucket-001'

def promote_best_model(**kwargs):
    """
    Read the latest validation results from S3, remove existing 'production' aliases,
    promote the best model to 'production' and remove its 'staging' alias,
    and promote the next best model to 'staging' for A/B testing.
    """
    # Get execution date from Airflow, default to current date if run standalone
    execution_date = kwargs.get('ds', datetime.now().strftime('%Y-%m-%d')) # Airflow execution date

    s3_client = boto3.client('s3')
    
    # Load validation results from S3
    s3_key_csv = f'validated_visualizations/model_performance_{execution_date}.csv'
    try:
        obj = s3_client.get_object(Bucket=S3_BUCKET, Key=s3_key_csv)
        df_results = pd.read_csv(obj['Body'])
    except Exception as e:
        print(f"Error loading validation results from s3://{S3_BUCKET}/{s3_key_csv}: {e}")
        return
    
    # Validate required columns
    if 'model_id' not in df_results.columns or 'f1' not in df_results.columns:
        print("Validation results must contain 'model_id' and 'f1' columns.")
        return
    
    # Sort models by F1 score to get best and next best
    df_results = df_results.sort_values(by='f1', ascending=False)
    if len(df_results) == 0:
        print("No models found in validation results.")
        return
    
    # Get best model
    best_model_row = df_results.iloc[0]
    best_model = best_model_row['model_id']
    best_f1 = best_model_row['f1']
    constant_model_threshold = 0.5  # Minimum F1 score threshold for promotion
    
    # Check if F1 score meets minimum threshold
    if best_f1 < constant_model_threshold:
        print(f"Best F1 score ({best_f1:.3f}) is below threshold of {constant_model_threshold:.3f}. Skipping promotion.")
        return
    
    # Strip version suffix (e.g., ':v12') from model_id if present
    best_model_name = best_model.split(':')[0]  # Extract model name (e.g., 'TitanicEnsembleModel')
    print(f"Best model by F1 score: {best_model_name} (F1 = {best_f1:.3f})")
    
    # Connect to MLflow
    mlflow.set_tracking_uri("http://mlflow:600")
    client = MlflowClient()
    
    # Remove existing 'production' aliases from all models
    try:
        registered_models = client.search_registered_models()
        for model in registered_models:
            for version in client.search_model_versions(f"name='{model.name}'"):
                if 'production' in version.aliases:
                    print(f"Removing 'production' alias from {model.name} version {version.version}")
                    client.delete_registered_model_alias(name=model.name, alias='production')
    except mlflow.exceptions.RestException as e:
        print(f"Error accessing MLflow registry to remove aliases: {e}")
        return
    
    # Promote the best model to 'production' and remove its 'staging' alias
    try:
        versions = client.get_latest_versions(best_model_name)
        if not versions:
            print(f"No versions found for model {best_model_name}.")
            return
        latest_version = max(versions, key=lambda v: int(v.version))
        print(f"Promoting {best_model_name} version {latest_version.version} to alias 'production'...")
        client.set_registered_model_alias(
            name=best_model_name,
            version=latest_version.version,
            alias="production"
        )
        # Remove 'staging' alias if it exists
        if 'staging' in latest_version.aliases:
            print(f"Removing 'staging' alias from {best_model_name} version {latest_version.version}")
            client.delete_registered_model_alias(name=best_model_name, alias='staging')
        print(f"Promoted {best_model_name} version {latest_version.version} to alias 'production'.")
        model_version = client.get_model_version(best_model_name, latest_version.version)
        print(f"Current aliases for {best_model_name} version {latest_version.version}: {model_version.aliases}, status={model_version.status}")
    except mlflow.exceptions.RestException as e:
        if "RESOURCE_DOES_NOT_EXIST" in str(e):
            print(f"Model {best_model_name} does not exist in MLflow registry yet.")
            return
        else:
            print(f"Error promoting model {best_model_name}: {e}")
            return
    
    # Promote the next best model to 'staging' for A/B testing (if available)
    if len(df_results) > 1:
        next_best_model_row = df_results.iloc[1]
        next_best_model = next_best_model_row['model_id']
        next_best_f1 = next_best_model_row['f1']
        next_best_model_name = next_best_model.split(':')[0]
        print(f"Next best model by F1 score: {next_best_model_name} (F1 = {next_best_f1:.3f})")
        
        try:
            versions = client.get_latest_versions(next_best_model_name)
            if not versions:
                print(f"No versions found for model {next_best_model_name}. Skipping staging promotion.")
                return
            latest_version = max(versions, key=lambda v: int(v.version))
            print(f"Promoting {next_best_model_name} version {latest_version.version} to alias 'staging'...")
            client.set_registered_model_alias(
                name=next_best_model_name,
                version=latest_version.version,
                alias="staging"
            )
            print(f"Promoted {next_best_model_name} version {latest_version.version} to alias 'staging'.")
            model_version = client.get_model_version(next_best_model_name, latest_version.version)
            print(f"Current aliases for {next_best_model_name} version {latest_version.version}: {model_version.aliases}, status={model_version.status}")
        except mlflow.exceptions.RestException as e:
            if "RESOURCE_DOES_NOT_EXIST" in str(e):
                print(f"Model {next_best_model_name} does not exist in MLflow registry yet.")
            else:
                print(f"Error promoting model {next_best_model_name} to staging: {e}")
    else:
        print("No next best model available for staging promotion.")

default_args = {
    'owner': 'jimmy',
    'start_date': datetime(2025, 7, 20),
}

with DAG(
    'promote_best_model',
    default_args=default_args,
    description='Promote the best model to production, next best to staging, and trigger retraining',
    schedule_interval='@weekly',
    catchup=False,
) as dag:
    promote_task = PythonOperator(
        task_id='promote_best_model',
        python_callable=promote_best_model,
    )
    trigger_retraining = TriggerDagRunOperator(
        task_id='trigger_retraining',
        
        #trigger titanic_ml_pipeline DAG to retrain models 
        trigger_dag_id='titanic_pipeline',
        wait_for_completion=True,  # Wait for titanic_pipeline to complete

    )
    promote_task >> trigger_retraining