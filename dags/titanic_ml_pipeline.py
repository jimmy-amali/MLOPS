# titanic_ml_pipeline.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime, timedelta
import os
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src directory to Python path for Airflow container
AIRFLOW_HOME = '/opt/airflow'
AIRFLOW_SRC_DIR = os.path.join(AIRFLOW_HOME, 'src')
if AIRFLOW_SRC_DIR not in sys.path:
    sys.path.append(AIRFLOW_SRC_DIR)

# Default arguments for all tasks
default_args = {
    'owner': 'jimmy',
    'retries': 3,
    'retry_delay': timedelta(minutes=200),
}

# Define the DAG
with DAG(
    'titanic_pipeline',
    default_args=default_args,
    description='Titanic ML pipeline with model versioning (5 stages)',
    schedule_interval='@daily',
    start_date=datetime(2025, 6, 17),
    catchup=False,
) as dag:

    S3_BUCKET = os.environ.get('AWS_S3_BUCKET')
    S3_PREFIX_RAW = f's3://{S3_BUCKET}/data/raw/'
    S3_PREFIX_PROCESSED = f's3://{S3_BUCKET}/data/processed/'

    def load_raw_data_task(**kwargs):
        """
        Task 1: Load raw Titanic data from CSV (now from S3)
        """
        # Import heavy libraries inside the task
        import pandas as pd
        from data import load_raw_data
        
        file_path = S3_PREFIX_RAW + 'train.csv'
        logger.info(f"Loading raw data from {file_path}")
        try:
            df = load_raw_data(file_path)
            logger.info(f"Raw data shape: {df.shape}")
        except Exception as e:
            logger.error(f"Loading raw data failed: {str(e)}")
            raise
        
        raw_df_path = S3_PREFIX_PROCESSED + 'raw_df.pkl'
        try:
            df.to_pickle(raw_df_path, storage_options={})
            logger.info(f"Raw data saved to {raw_df_path}")
        except Exception as e:
            logger.error(f"Failed to save raw data: {str(e)}")
            raise

    def preprocess_data_task(**kwargs):
        """
        Task 2: Clean data and apply feature engineering
        """
        import pandas as pd
        from data import preprocess_data
        
        processed_dir = S3_PREFIX_PROCESSED
        raw_df_path = processed_dir + 'raw_df.pkl'
        logger.info(f"Loading raw data from {raw_df_path}")
        try:
            df = pd.read_pickle(raw_df_path, storage_options={})
            logger.info(f"Loaded raw data shape: {df.shape}")
        except Exception as e:
            logger.error(f"Failed to load raw data: {str(e)}")
            raise
        
        try:
            preprocessed_df = preprocess_data(df)
            logger.info(f"Preprocessed data shape: {preprocessed_df.shape}")
            logger.info(f"Features: {preprocessed_df.columns.tolist()}")
        except Exception as e:
            logger.error(f"Preprocessing failed: {str(e)}")
            raise
        
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        try:
            preprocessed_df.to_pickle(preprocessed_df_path, storage_options={})
            logger.info(f"Preprocessed data saved to {preprocessed_df_path}")
        except Exception as e:
            logger.error(f"Failed to save preprocessed data: {str(e)}")
            raise

    def split_and_balance_data_task(**kwargs):
        """
        Task 3: Split data into train/test sets and apply SMOTE
        """
        import pandas as pd
        from data import split_and_balance_data
        
        processed_dir = S3_PREFIX_PROCESSED
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        logger.info(f"Loading preprocessed data from {preprocessed_df_path}")
        try:
            df = pd.read_pickle(preprocessed_df_path, storage_options={})
            logger.info(f"Loaded preprocessed data shape: {df.shape}")
        except Exception as e:
            logger.error(f"Failed to load preprocessed data: {str(e)}")
            raise
        
        try:
            X_train, y_train, X_test, y_test = split_and_balance_data(df)
            logger.info(f"Train data shape: X_train={X_train.shape}, y_train={y_train.shape}")
            logger.info(f"Test data shape: X_test={X_test.shape}, y_test={y_test.shape}")
        except Exception as e:
            logger.error(f"Split and balance failed: {str(e)}")
            raise
        
        try:
            X_train.to_pickle(processed_dir + 'X_train.pkl', storage_options={})
            y_train.to_pickle(processed_dir + 'y_train.pkl', storage_options={})
            X_test.to_pickle(processed_dir + 'X_test.pkl', storage_options={})
            y_test.to_pickle(processed_dir + 'y_test.pkl', storage_options={})
            logger.info(f"Train/test data saved to {processed_dir}")
        except Exception as e:
            logger.error(f"Failed to save train/test data: {str(e)}")
            raise

    def setup_mlflow():
        """Helper function to setup MLflow connection inside tasks"""
        import mlflow
        try:
            # Only set tracking URI if MLflow service is available
            mlflow_uri = os.environ.get('MLFLOW_TRACKING_URI', 'http://mlflow:600')
            mlflow.set_tracking_uri(mlflow_uri)
            # Test connection with a timeout
            mlflow.set_experiment("Titanic Model Experiments")
            logger.info(f"MLflow connected successfully to {mlflow_uri}")
        except Exception as e:
            logger.warning(f"MLflow connection failed: {str(e)}. Continuing without MLflow.")
            # Set to local file system as fallback
            mlflow.set_tracking_uri("file:///tmp/mlflow")
            mlflow.set_experiment("Titanic Model Experiments")

    def kfold_cross_validation_ensemble_task(**kwargs):
        """
        Task: Perform k-fold cross-validation for the ensemble model and log average metrics to MLflow.
        """
        import pandas as pd
        import mlflow
        from train import cross_validate_model
        
        setup_mlflow()
        
        processed_dir = S3_PREFIX_PROCESSED
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        logger.info(f"Loading preprocessed data from {preprocessed_df_path} for k-fold CV (ensemble)")
        try:
            df = pd.read_pickle(preprocessed_df_path, storage_options={})
        except Exception as e:
            logger.error(f"Failed to load preprocessed data: {str(e)}")
            raise
        
        avg_metrics = cross_validate_model(df, model_type='ensemble', k=5)
        
        # Log average metrics to MLflow
        try:
            with mlflow.start_run(run_name="kfold_ensemble_cv"):
                mlflow.log_param("model_type", "ensemble")
                for metric, value in avg_metrics.items():
                    mlflow.log_metric(f"kfold_{metric}", value)
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {str(e)}")
        
        logger.info(f"K-Fold CV average metrics (ensemble): {avg_metrics}")

    def kfold_cross_validation_decision_tree_task(**kwargs):
        """
        Task: Perform k-fold cross-validation for the decision tree model and log average metrics to MLflow.
        """
        import pandas as pd
        import mlflow
        from train import cross_validate_model
        
        setup_mlflow()
        
        processed_dir = S3_PREFIX_PROCESSED
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        logger.info(f"Loading preprocessed data from {preprocessed_df_path} for k-fold CV (decision tree)")
        try:
            df = pd.read_pickle(preprocessed_df_path, storage_options={})
        except Exception as e:
            logger.error(f"Failed to load preprocessed data: {str(e)}")
            raise
        
        avg_metrics = cross_validate_model(df, model_type='decision_tree', k=5)
        
        # Log average metrics to MLflow
        try:
            with mlflow.start_run(run_name="kfold_decision_tree_cv"):
                mlflow.log_param("model_type", "decision_tree")
                for metric, value in avg_metrics.items():
                    mlflow.log_metric(f"kfold_{metric}", value)
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {str(e)}")
        
        logger.info(f"K-Fold CV average metrics (decision tree): {avg_metrics}")

    def train_and_register_final_ensemble_model_task(**kwargs):
        """
        Task: Train a final ensemble model on the full dataset, log and register it in MLflow.
        """
        import pandas as pd
        import mlflow
        import mlflow.sklearn
        from sklearn.preprocessing import StandardScaler
        from imblearn.over_sampling import SMOTE
        from train import train_and_evaluate_model
        
        setup_mlflow()
        
        processed_dir = S3_PREFIX_PROCESSED
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        logger.info(f"Loading preprocessed data from {preprocessed_df_path} for final model training")
        try:
            df = pd.read_pickle(preprocessed_df_path, storage_options={})
        except Exception as e:
            logger.error(f"Failed to load preprocessed data: {str(e)}")
            raise
        
        # Prepare features and target
        X = df.drop('survived', axis=1)
        y = df['survived']
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        
        # Train model
        model, accuracy, f1 = train_and_evaluate_model(X_res, y_res, X_res, y_res)
        
        # Log and register model in MLflow
        try:
            with mlflow.start_run(run_name="final_ensemble_model"):
                mlflow.log_param("model_type", "ensemble_final_full_data")
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("f1", f1)
                mlflow.sklearn.log_model(model, "model", registered_model_name="TitanicEnsembleModel")
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {str(e)}")
        
        logger.info(f"Final ensemble model trained with accuracy={accuracy:.4f}, f1={f1:.4f}")

    def train_and_register_final_random_forest_model_task(**kwargs):
        """
        Task: Train a final Random Forest model on the full dataset, log and register it in MLflow.
        """
        import pandas as pd
        import mlflow
        import mlflow.sklearn
        from sklearn.preprocessing import StandardScaler
        from imblearn.over_sampling import SMOTE
        from train import train_and_evaluate_model_b
        
        setup_mlflow()
        
        processed_dir = S3_PREFIX_PROCESSED
        preprocessed_df_path = processed_dir + 'preprocessed_df.pkl'
        logger.info(f"Loading preprocessed data from {preprocessed_df_path} for final Random Forest model training")
        try:
            df = pd.read_pickle(preprocessed_df_path, storage_options={})
        except Exception as e:
            logger.error(f"Failed to load preprocessed data: {str(e)}")
            raise
        
        # Prepare features and target
        X = df.drop('survived', axis=1)
        y = df['survived']
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        
        # Train model
        model, accuracy, f1 = train_and_evaluate_model_b(X_res, y_res, X_res, y_res)
        
        # Log and register model in MLflow
        try:
            with mlflow.start_run(run_name="final_random_forest_model"):
                mlflow.log_param("model_type", "random_forest_final_full_data")
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("f1", f1)
                mlflow.sklearn.log_model(model, "model", registered_model_name="TitanicRandomForestModel")
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {str(e)}")
        
        logger.info(f"Final Random Forest model trained with accuracy={accuracy:.4f}, f1={f1:.4f}")

    # Define tasks
    load_task = PythonOperator(
        task_id='load_raw_data',
        python_callable=load_raw_data_task,
    )
    
    preprocess_task = PythonOperator(
        task_id='preprocess_data',
        python_callable=preprocess_data_task,
    )
    
    split_task = PythonOperator(
        task_id='split_and_balance_data',
        python_callable=split_and_balance_data_task,
    )
    
    kfold_ensemble_task = PythonOperator(
        task_id='kfold_cross_validation_ensemble',
        python_callable=kfold_cross_validation_ensemble_task,
    )
    
    kfold_decision_tree_task = PythonOperator(
        task_id='kfold_cross_validation_decision_tree',
        python_callable=kfold_cross_validation_decision_tree_task,
    )
    
    train_and_register_final_ensemble_task = PythonOperator(
        task_id='train_and_register_final_ensemble_model',
        python_callable=train_and_register_final_ensemble_model_task,
    )

    train_and_register_final_random_forest_task = PythonOperator(
        task_id='train_and_register_final_random_forest_model',
        python_callable=train_and_register_final_random_forest_model_task,
    )

    trigger_promote_dag = TriggerDagRunOperator(
        task_id='trigger_promote_latest_models',
        trigger_dag_id='promote_latest_models',
    )

    # Set dependencies
    load_task >> preprocess_task >> split_task >> kfold_ensemble_task
    load_task >> preprocess_task >> split_task >> kfold_decision_tree_task
    
    kfold_ensemble_task >> train_and_register_final_ensemble_task
    kfold_decision_tree_task >> train_and_register_final_random_forest_task

    [train_and_register_final_ensemble_task, train_and_register_final_random_forest_task] >> trigger_promote_dag