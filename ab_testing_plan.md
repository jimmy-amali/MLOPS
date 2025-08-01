## A/B Testing Implementation

### Testing Strategy
The project implements a systematic A/B testing approach to compare model performance in real-world conditions:

1. **Request Routing**:
   - Each incoming request is assigned a unique request ID (within range of Titanic passenger IDs)
   - Odd-numbered requests → Model A (current production model)
   - Even-numbered requests → Model B (candidate model)

2. **Data Collection**:
   - Both models write predictions to a centralized `predictions.csv` file
   - Each prediction is tagged with the model ID that generated it
   - All request features are preserved for later analysis

3. **Performance Evaluation**:
   - Ground truth data is stored in `groundtruth.csv`
   - An evaluation script compares predictions against ground truth
   - Statistical significance tests determine if differences are meaningful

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

### Evaluation Process
An `evaluation.py` script analyzes the collected data to:
1. Calculate performance metrics for each model (accuracy, F1, precision, recall)
2. Perform statistical significance testing on the differences
3. Generate visualizations comparing model performance
4. Recommend whether to promote Model B to production