from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import sys  # For system-specific parameters and functions
import mlflow  # MLflow for experiment tracking and model registry
import os  # For operating system dependent functionality
import logging  # Logging for debugging
from airflow.operators.trigger_dagrun import TriggerDagRunOperator



# Configure logging to track execution details
logging.basicConfig(level=logging.INFO)  # Set logging level to INFO
logger = logging.getLogger(__name__)  # Get logger for this module

# Configure Mlflow
# mlflow.set_tracking_uri('http://mlflow:600')  # Set MLflow tracking URI

experiment = mlflow.set_experiment("Titanic Model Experiments")  # Set experiment
# Add src directory to Python path for Airflow container
AIRFLOW_HOME = '/opt/airflow'  # Airflow home directory
AIRFLOW_SRC_DIR = os.path.join(AIRFLOW_HOME, 'src')  # Path to src in Airflow
if AIRFLOW_SRC_DIR not in sys.path:
    sys.path.append(AIRFLOW_SRC_DIR)  # Add to sys.path

from validate_analysis import run_validation_analysis


default_args = {
    'owner': 'jimmy',
    'start_date': datetime(2025, 7, 20),  # Set to a past Sunday for weekly scheduling
}

with DAG(
    'weekly_validation_analysis',
    default_args=default_args,
    description='Run weekly validation analysis and upload results to S3',
    schedule_interval='@weekly',
    catchup=False,
) as dag:
    run_analysis_task = PythonOperator(
        task_id='run_validation_analysis',
        python_callable=run_validation_analysis,
    )

    trigger_promotion = TriggerDagRunOperator(
        
        #trigger promote_best_model DAG to promote best model
        task_id='trigger_promotion',
        trigger_dag_id='promote_best_model',
        wait_for_completion=True,  # Wait for promote_best_model to complete
    )
    run_analysis_task >> trigger_promotion