Testing the Titanic Survival Prediction Pipeline
Purpose
This document outlines tests for the /predict_survival endpoint of the Titanic survival prediction pipeline, implemented in ml_pipeline_project/. The tests verify that the FastAPI endpoint (src/api.py) correctly processes input features and returns survival predictions (0 = not survived, 1 = survived) using a Random Forest model trained on the Titanic dataset (src/train.py). The tests help ensure the pipeline is functional, the model generalizes to new inputs, and preprocessing aligns between training and inference.
The Titanic dataset predicts passenger survival based on features like Age, Fare, Sex, SibSp (siblings/spouses aboard), Parch (parents/children aboard), Pclass (passenger class), and Embarked (port of embarkation: C=Cherbourg, Q=Queenstown, S=Southampton). The model learns patterns such as higher survival rates for females, younger passengers, and 1st-class passengers.
Test Commands and Results
Below are curl commands testing the /predict_survival endpoint, with inputs and outputs.
Test 1: Male, Age 20, High Fare
curl -X POST http://localhost:8000/predict_survival \
-H "Content-Type: application/json" \
-d '{"Age":20,"Fare":100,"Sex":0,"SibSp":1,"Parch":2,"Pclass":1,"Embarked":"C"}'

Output: {"prediction":0}
Why: Male passengers had a low survival rate (~19% vs. ~74% for females). Despite high fare and 1st class, Sex=0 dominates the prediction.
Test 2: Female, Age 18, High Fare
curl -X POST http://localhost:8000/predict_survival \
-H "Content-Type: application/json" \
-d '{"Age":18,"Fare":100,"Sex":1,"SibSp":0,"Parch":2,"Pclass":1,"Embarked":"C"}'

Output: {"prediction":1}
Why: Young female in 1st class has high survival odds due to Sex=1, young Age, and Pclass=1.
Test 3: Female, Age 18, Low Fare
curl -X POST http://localhost:8000/predict_survival \
-H "Content-Type: application/json" \
-d '{"Age":18,"Fare":10,"Sex":1,"SibSp":0,"Parch":2,"Pclass":1,"Embarked":"C"}'

Output: {"prediction":1}
Why: Similar to Test 2, young female in 1st class predicts survival, even with lower fare, as Sex and Pclass are strong predictors.
Test 4: Female, Age 70, Low Fare
curl -X POST http://localhost:8000/predict_survival \
-H "Content-Type: application/json" \
-d '{"Age":70,"Fare":10,"Sex":1,"SibSp":0,"Parch":2,"Pclass":1,"Embarked":"C"}'

Output: {"prediction":0}
Why: Older age (Age=70) negatively impacts survival, outweighing Sex=1 and Pclass=1.
Test 5: Female, Age 70, High Fare
curl -X POST http://localhost:8000/predict_survival \
-H "Content-Type: application/json" \
-d '{"Age":70,"Fare":100,"Sex":1,"SibSp":0,"Parch":2,"Pclass":1,"Embarked":"C"}'

Output: {"prediction":0}
Why: Similar to Test 4, high age dominates, leading to a non-survival prediction despite high fare.
Why Predictions Happen
The Random Forest model, trained on the Titanic dataset (data/raw/train.csv), uses features including:

Age, Fare, Sex, sibsp, Parch, Pclass, Embarked
Derived features: FamilySize (sibsp + Parch + 1), FarePerPerson (Fare / FamilySize)

Key patterns in the dataset:

Sex: Females (Sex=1) had a ~74% survival rate vs. ~19% for males (Sex=0).
Age: Younger passengers were more likely to survive.
Pclass: 1st-class passengers (Pclass=1) had higher survival rates (63%) than 3rd-class (24%).
Fare: Higher fares often correlate with better class and survival.
Embarked: Passengers from Cherbourg (C) had slightly higher survival rates.

The model’s predictions reflect these patterns. For example, Tests 2 and 3 predict survival due to Sex=1, young Age, and Pclass=1, while Tests 4 and 5 predict non-survival due to high Age.
Pipeline Setup
The pipeline (ml_pipeline_project/) includes:

Data Preprocessing (src/data.py): Loads train.csv, handles missing values, encodes Sex and Embarked, creates FamilySize and FarePerPerson, and applies SMOTE for class imbalance.
Training (src/train.py): Trains a Random Forest model, logs metrics (accuracy ~0.71, F1 ~0.46) to MLflow, and registers the model in the Production stage.
API (src/api.py): Serves predictions via FastAPI, aligning input preprocessing with training.
Tests (tests/): Unit tests verify data loading and API functionality.

Previous issues (e.g., feature mismatches like SibSp vs. sibsp, Embarked_Q vs. Embarked) were resolved by aligning preprocessing and clearing MLflow artifacts.
Running the Tests

Start MLflow:mlflow server --host 0.0.0.0 --port 5000


Train the Model:cd ml_pipeline_project
PYTHONPATH=. python src/train.py


Start the API:PYTHONPATH=. python src/api.py


Run Tests:
Execute each curl command above.
Verify outputs match the expected predictions.
Check MLflow UI (http://localhost:5000) for logged metrics.



Notes

Metrics: The model’s accuracy (0.71) and F1 score (0.46) can improve with the full Kaggle dataset (~891 rows) and hyperparameter tuning.
Future Work: Add Docker, CI/CD, or A/B testing for production deployment.

