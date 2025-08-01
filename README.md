# ML Pipeline Project
A machine learning pipeline for Titanic survival prediction using FastAPI and Apache Airflow.

## Project Overview
This project implements an end-to-end machine learning pipeline for predicting Titanic passenger survival. It includes data preprocessing, model training, versioned model saving, and a FastAPI service for making predictions. Apache Airflow is used for workflow orchestration. The project has evolved from a single-model approach to a robust A/B testing framework, enabling real-world experimentation and model comparison.

![ML Pipeline Architecture](img/ml_plan.png)

## Dataset
The project uses the Titanic dataset from Kaggle: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/datasets/heptapod/titanic)

## Columns of Interest
- **Passenger ID**: Unique identifier for each passenger
- **Age**: Age of the passenger
- **Fare**: Ticket fare
- **Sex**: Gender (encoded as 0=male, 1=female)
- **Sibsp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard
- **Pclass**: Passenger class (1=1st, 2=2nd, 3=3rd)
- **Embarked**: Port of embarkation (0=Cherbourg, 1=Queenstown, 2=Southampton)
- **Survived**: Target variable (0=died, 1=survived)

## Data Insights

### Passenger Class (Pclass)
The dataset contains three passenger classes:
- Class 1: First class passengers (highest socioeconomic status)
- Class 2: Second class passengers (middle socioeconomic status)
- Class 3: Third class passengers (lowest socioeconomic status)

Analysis shows that passenger class was strongly correlated with survival rates. First class passengers had significantly higher survival rates compared to third class passengers, reflecting the "women and children first" policy as well as the location of cabins (first class cabins were closer to lifeboats).

### Port of Embarkation (Embarked)
The dataset encodes ports of embarkation as:
- 0: Cherbourg (C)
- 1: Queenstown (Q)
- 2: Southampton (S)

Most passengers boarded at Southampton (the first departure point), with smaller numbers joining at Cherbourg (France) and Queenstown (Ireland). Interestingly, passengers who embarked from Cherbourg tended to be in higher classes and had higher survival rates compared to those who boarded at Southampton.

## Model Evolution

### Initial Baseline Model
- **Base Model**: Random Forest Classifier
- **Basic Feature Engineering**:
  - FamilySize: Total number of family members (including self)
  - FarePerPerson: Adjusted fare per person to account for family size
- **Initial Performance**:
  - Accuracy: 0.6870 (baseline performance, typical for simple models on this dataset)
  - F1 Score: 0.5000 (indicates poor balance between precision and recall)

### Enhanced Model (Model A)
- **Model Architecture**: Voting Ensemble of:
  - RandomForest (200 trees, max_depth=10, class_weight='balanced') - captures complex non-linear relationships and handles class imbalance
  - GradientBoosting (200 trees, learning_rate=0.1, max_depth=5) - focuses on correcting errors of previous models, strong with numerical features
  - LogisticRegression (C=1.0, class_weight='balanced') - provides probabilistic interpretation and handles linear boundaries efficiently

- **Current Performance**:
  - Accuracy: 0.7595 (+7.25%) - significant improvement, approaching state-of-the-art for this dataset
  - F1 Score: 0.5772 (+7.72%) - better balance between precision and recall, especially important for minority class
  - ROC AUC: 0.7962 - strong discriminative ability, indicates good ranking of survival probabilities

### A/B Testing and Model B (Decision Tree)
- **Model B**: Introduced as a simple Decision Tree Classifier for comparison against the ensemble (Model A).
- **Parallel Training**: Both models are trained and versioned in parallel, with timestamped filenames for reproducibility and tracking.
- **A/B Routing**: The API randomly assigns each prediction request to Model A or Model B based on request_id parity (odd → Model A, even → Model B).
- **Logging**: All predictions, features, and model assignments are logged to `predictions.csv` for later analysis. All categorical features (Sex, Embarked) are integer-encoded in logs, regardless of input format.

## Project Structure
```
ml_pipeline_project/
├── airflow/                # Airflow home directory
│   ├── dags/               # Airflow DAG definitions
│   │   └── titanic_ml_pipeline.py  # ML pipeline DAG
├── data/
│   ├── processed/          # Processed data files
│   └── raw/
│       └── train.csv       # Original Titanic dataset
├── img/                    # Project images
│   └── ml_plan.png         # ML pipeline architecture diagram
├── models/                 # Versioned model files
├── scripts/                # Utility scripts
│   ├── setup_airflow.sh    # Setup Airflow
│   ├── start_airflow.sh    # Start Airflow services
│   ├── stop_airflow.sh     # Stop Airflow services
│   └── test_improved_model.py  # Script to test model performance
├── src/
│   ├── __init__.py
│   ├── api.py              # FastAPI implementation
│   ├── data.py             # Data preprocessing and feature engineering
│   └── train.py            # Enhanced model training
├── tests/
│   ├── test_api.py
│   └── test_data.py
├── .gitignore
├── README.md
└── requirements.txt
```

Dataset URL: [Titanic Dataset on Kaggle](https://www.kaggle.com/datasets/heptapod/titanic?resource=download)
## Technologies Used
- **Python**: 3.10+
- **FastAPI**: Web framework for API development
- **Apache Airflow**: Workflow orchestration
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation
- **imbalanced-learn**: SMOTE for handling class imbalance

## Setup and Installation
1. Clone the repository
2. Create a virtual environment: `python -m venv env`
3. Activate the environment: 
   - Windows: `env\Scripts\activate`
   - Unix/MacOS: `source env/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`

### MLflow Setup
- **No MLflow**: Model versioning is handled by timestamped filenames in the `models/` directory and CSV logging, not by MLflow.

### Airflow Setup
1. Make the setup script executable: `chmod +x scripts/setup_airflow.sh`
2. Run the setup script: `./scripts/setup_airflow.sh`
3. Start Airflow services: `./scripts/start_airflow.sh`
4. Access Airflow UI at: `http://localhost:8080`
5. To stop Airflow: `./scripts/stop_airflow.sh`

### API Setup
1. Run the API: `python src/api.py`
2. Access API documentation at: `http://localhost:8000/docs`
   - If no models are found, the API will instruct you to run `src/train.py` or the Airflow pipeline to generate models.

## API and Model Serving

### API Endpoints
- **POST /predict_survival**: Predict survival probability for a passenger
  - Input: JSON with passenger attributes (Age, Fare, Sex, SibSp, Parch, Pclass, Embarked)
  - Output: JSON with prediction (0=died, 1=survived)
- **GET /health**: Health check endpoint

### Model Loading Strategy
The API implements a robust model loading strategy:
1. Attempts to load the latest model from timestamped files
2. Loads both Model A (ensemble) and Model B (decision tree) at startup
3. Applies the same feature engineering as during training
4. Ensures feature alignment between training and inference
5. If models are missing, logs an error and instructs the user to run training

### Usage Example
To make a prediction:
```bash
curl -X POST "http://localhost:8000/predict_survival" -H "Content-Type: application/json" -d '{"Age": 22, "Fare": 7.25, "Sex": 0, "SibSp": 1, "Parch": 0, "Pclass": 3, "Embarked": 2}'
```

### Performance Metrics
The enhanced model is evaluated on multiple metrics:
- **Accuracy**: 0.7595 (proportion of correct predictions)
- **F1 Score**: 0.5772 (harmonic mean of precision and recall)
- **Precision**: 0.5309 (proportion of positive identifications that were correct)
- **Recall**: 0.6324 (proportion of actual positives that were identified)
- **ROC AUC**: 0.7962 (area under the ROC curve, measuring discrimination)

## ML Pipeline Implementation

### Airflow DAG
The project uses an Airflow DAG to orchestrate the ML pipeline with the following tasks:

1. **load_raw_data**: Reads the Titanic CSV and saves as pickle
2. **preprocess_data**: Applies feature engineering and preprocessing
3. **split_and_balance_data**: Creates train/test sets 
4. **train_and_evaluate_model**: Trains the ensemble model and evaluates performance
5. **save_versioned_model**: Saves the model with timestamp versioning and cleans up temp files

The DAG is scheduled to run every 5 minutes for demonstration purposes but can be adjusted for production use.

### Manual Training
For quick experimentation, you can run:
```bash
python3 src/train.py
```
This will train both models and save them with timestamped filenames in the `models/` directory.

### Model Testing (Model A)
To evaluate model performance:
```bash
python3 scripts/test_improved_model.py
```
This script provides detailed metrics and feature importance analysis for Model A.

## A/B Testing Implementation

### Testing Strategy
The project implements a systematic A/B testing approach to compare model performance in real-world conditions:

1. **Request Routing**:
   - Each incoming request is assigned a unique request ID (within range of Titanic passenger IDs)
   - Odd-numbered requests → Model A (ensemble)
   - Even-numbered requests → Model B (decision tree)

2. **Data Collection**:
   - All predictions are logged to `predictions.csv` with all input features and the model used
   - All categorical features are integer-encoded in logs

3. **Performance Evaluation**:
   - Ground truth data is stored in `groundtruth.csv` (generated from `train.csv`)
   - The analysis script compares predictions against ground truth and computes metrics for each model

### Data Schema

#### predictions.csv
| Column Name | Data Type | Description |
|-------------|-----------|-------------|
| request_id  | String    | Unique ID for the request (matches PassengerId from train.csv) |
| model_id    | String    | Model that made the prediction (model_a or model_b) |
| prediction  | Integer   | Predicted Survived value (0 = did not survive, 1 = survived) |
| Age         | Float     | Passenger's age (from request) |
| Fare        | Float     | Ticket fare (from request) |
| Sex         | Integer   | Passenger's sex (0 = male, 1 = female) |
| SibSp       | Integer   | Number of siblings/spouses aboard |
| Parch       | Integer   | Number of parents/children aboard |
| Pclass      | Integer   | Passenger class (1, 2, 3) |
| Embarked    | Integer   | Port of embarkation (0, 1, 2) |

#### groundtruth.csv
| Column Name  | Data Type | Description |
|--------------|-----------|-------------|
| PassengerId  | Integer   | Unique ID for the passenger (matches request_id) |
| Survived     | Integer   | Actual survival outcome (0 = did not survive, 1 = survived) |
| Age          | Float     | Passenger's age (for reference) |
| Fare         | Float     | Ticket fare (for reference) |
| Sex          | Integer   | Passenger's sex (0 = male, 1 = female) |
| sibsp        | Integer   | Number of siblings/spouses aboard |
| Parch        | Integer   | Number of parents/children aboard |
| Pclass       | Integer   | Passenger class (1, 2, 3) |
| Embarked     | Integer   | Port of embarkation (0, 1, 2) |

### Evaluation and Analysis Pipeline

#### Ground Truth Generation
To generate `groundtruth.csv` from the original Titanic data:
```bash
python3 src/create_ground_truth.py
```

#### Fake Data Generation (for Testing - predictions.csv)
To generate fake prediction data for testing the analysis pipeline:
```bash
python3 src/generate_fake_predictions.py
```

#### Analysis and Visualization
To analyze and compare model performance:
```bash
python3 src/validate_analysis.py
```
- Joins predictions with ground truth
- Computes accuracy, F1, precision, recall for each model
- Generates a bar chart comparing the models
- Warns if metrics are undefined due to small sample sizes

## Project Timeline and Achievements

1. **Initial Setup**:
   - Created project structure
   - Implemented basic data processing
   - Deployed simple RandomForest model
   - Set up Airflow for orchestration

2. **Model Performance Enhancement**:
   - Improved feature engineering with domain knowledge
   - Implemented ensemble learning approach
   - Added feature scaling and stratified sampling
   - Achieved 7.25% accuracy improvement

3. **Pipeline Optimization**:
   - Added automatic cleanup of temporary files
   - Enhanced error handling in pipeline tasks
   - Improved logging for better debugging
   - Added model versioning with metadata

4. **A/B Testing and Evaluation**:
   - Implemented Decision Tree as Model B
   - Updated API and Airflow to support both models
   - Built robust logging and evaluation pipeline for real-world experimentation
   - Added script-based ground truth and fake data generation for robust testing

## Troubleshooting

### Airflow Database Issues
If you encounter database errors like "no such table: session", try:
1. Stop any running Airflow processes: `./scripts/stop_airflow.sh`
2. Reset the Airflow database: `./scripts/setup_airflow.sh`
3. Start Airflow again: `./scripts/start_airflow.sh`

### Model Versioning
The system maintains versioned models with timestamps:
```bash
ls -lt models/survival_model_*.pkl
```

Example output:
```
-rw-rw-r-- 1 jimmy jimmy 4490471 Jun 18 10:59 models/survival_model_2025-06-18T10:59:51.pkl
-rw-rw-r-- 1 jimmy jimmy 4892089 Jun 17 11:37 models/survival_model_2025-06-17T11:37:45.pkl
```

- If the API cannot find models, run `python3 src/train.py` or the Airflow pipeline to generate them.
- If predictions or ground truth files are missing, rerun the relevant scripts to regenerate them.

## Cloud Deployment Plan

### Proposed Architecture
The deployment is simplified since the FastAPI service itself handles A/B routing between Model A and Model B. Only a single FastAPI container is required—no need for NGINX or multiple FastAPI services.

### High-Level Architecture

#### Model Serving:
- **FastAPI Service**: One container running the FastAPI app, which loads both Model A and Model B and routes prediction requests internally based on request_id parity (odd → Model A, even → Model B).
- **AWS ECS (Fargate)**: Hosts the FastAPI container, managed for scalability and low maintenance.
- **Application Load Balancer (ALB)**: Distributes incoming HTTP requests directly to the FastAPI service.
- **Amazon S3**: Stores trained model artifacts and CSVs (predictions.csv, groundtruth.csv, train.csv).

#### Model Training:
- **Airflow DAG**: Automates training of both models using train.csv, saves models to S3.
- **AWS MWAA**: Runs Airflow for scheduling and managing training pipelines.
- **Amazon EC2 (Spot Instances)**: Used by Airflow tasks for training (cost-optimized).

#### Networking:
- **Amazon VPC**: Isolates resources with private subnets for ECS and MWAA, public subnets for ALB.
- **Security Groups**: Restrict access (e.g., ALB only allows HTTP, ECS only allows ALB traffic).

#### CI/CD:
- **Github Actions**: Builds and deploys the FastAPI container image to Amazon ECR, updates ECS service.
- **Amazon ECR**: Stores Docker images for FastAPI.

#### Monitoring and Logging:
- **Amazon CloudWatch**: Logs, metrics, and alarms for ECS, MWAA, and ALB.
- **S3 Access Logging**: Tracks access to model and CSV artifacts.

#### Data Storage:
- **S3 Buckets**: Separate buckets for models, CSVs, and Airflow DAGs.

##### Example S3 Bucket Structure
Suppose the S3 bucket is named `titanic-ml-pipeline-prod`. One might organize your objects as follows:

```
titanic-ml-pipeline-prod/
├── models/
│   ├── survival_model_2025-06-18T10:59:51.pkl
│   ├── survival_model_2025-06-17T11:37:45.pkl
│   └── ...
├── csvs/
│   ├── predictions.csv
│   ├── groundtruth.csv
│   └── ...
├── airflow/
│   └── dags/
│       └── titanic_ml_pipeline.py
└── data/
    └── raw/
        └── train.csv
```

- `models/`: Stores all versioned model files (e.g., `.pkl` files)
- `csvs/`: Stores predictions, ground truth, and any other CSV logs
- `airflow/dags/`: Stores your Airflow DAG scripts
- `data/raw/`: Stores the original Titanic dataset or any other raw data files

Migrating Airflow to Docker Compose

> Ensure you have the following directories in your project root:
> - ./dags (for Airflow DAG scripts)
> - ./src (for source code)
> - ./data (for raw and processed data)
> - ./models (for model artifacts)
> - ./logs (for Airflow and pipeline logs)
> - ./plugins (for custom Airflow plugins)
> - ./config (for Airflow and project configs)
> - (Optional) ./mlruns (for MLflow experiment tracking)

## AWS IAM User Setup for S3 Access

To enable MLflow and other services to access S3, follow these steps:

1. **Create an IAM User:**
   - Go to the AWS Console → IAM → Users → Add user.
   - Enable "Programmatic access".

2. **Attach Required Policies:**
   - Attach the following policies to the user:
     - `AmazonS3FullAccess` (or a custom policy with the necessary S3 permissions)
     - (Optional) `AmazonEC2ReadOnlyAccess` or others as needed for your use case.

3. **Get Access and Secret Keys:**
   - After creating the user, download or copy the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

4. **Pass Keys as Environment Variables:**
   - Add the keys to your `.env` file or export them in your shell:
     ```sh
     export AWS_ACCESS_KEY_ID=your-access-key
     export AWS_SECRET_ACCESS_KEY=your-secret-key
     export AWS_DEFAULT_REGION=your-region
     ```
   - Or add them to your `.env` file:
     ```env
     AWS_ACCESS_KEY_ID=your-access-key
     AWS_SECRET_ACCESS_KEY=your-secret-key
     AWS_DEFAULT_REGION=your-region
     ```

5. **Use in Docker Compose:**
   - The `docker-compose.yaml` is configured to use these environment variables for S3 access.

---
