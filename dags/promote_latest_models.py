from airflow import DAG  # Import Airflow DAG class
from airflow.operators.python import PythonOperator  # Import PythonOperator for tasks
from datetime import datetime  # For specifying start date
import mlflow  # MLflow for model registry
from mlflow.tracking import MlflowClient  # MLflow client
import mlflow.exceptions  # MLflow exceptions for error handling

# **kwargs : allows airflow to inject other arguments to my functions so that I can access stuff like
# execution_date, example(execution_date = kwargs['ds'])

def promote_model_to_staging(model_name, **kwargs):
    """
    Promote the latest version of a model to the 'staging' alias in MLflow Model Registry.
    """
    mlflow.set_tracking_uri("http://mlflow:600")  # Set MLflow tracking URI
    client = MlflowClient()  # Create MLflow client
    try:
        versions = client.get_latest_versions(model_name)  # Get all versions
        if not versions:
            print(f"No versions found for {model_name}.")
            return
        latest = max(versions, key=lambda v: int(v.version))  # Find latest version
        print(f"Promoting {model_name} version {latest.version} to alias 'staging'...")
        client.set_registered_model_alias(
            name=model_name,
            version=latest.version,
            alias="staging"
        )  # Set alias
        print(f"Promoted {model_name} version {latest.version} to alias 'staging'.")
        model_version = client.get_model_version(model_name, latest.version)  # Get model version info
        print(f"Current aliases for {model_name} version {latest.version}: {model_version.aliases}, status={model_version.status}")
    except mlflow.exceptions.RestException as e:
        if "RESOURCE_DOES_NOT_EXIST" in str(e):
            print(f"Model {model_name} does not exist in MLflow registry yet.")
        else:
            print(f"Error promoting model {model_name}: {e}")

def promote_ensemble(**kwargs):
    promote_model_to_staging("TitanicEnsembleModel", **kwargs)  # Promote ensemble model

def promote_random_forest(**kwargs):
    promote_model_to_staging("TitanicRandomForestModel", **kwargs)  # Promote random forest model

default_args = {
    'owner': 'jimmy',
    'start_date': datetime(2025, 7, 2),
}

with DAG(
    'promote_latest_models', #dag_id
    default_args=default_args,
    description='Promote latest MLflow model versions to alias staging',
    schedule_interval=None,  # Manual trigger
    catchup=False,
) as dag:
    promote_ensemble_task = PythonOperator(
        task_id='promote_ensemble_model',
        python_callable=promote_ensemble,
    )
    promote_random_forest_task = PythonOperator(
        task_id='promote_random_forest_model',
        python_callable=promote_random_forest,
    )
    promote_ensemble_task >> promote_random_forest_task  # Set task dependency 