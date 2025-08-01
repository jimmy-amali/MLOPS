#!/bin/bash

# Set the base URL for the API
API_URL="http://localhost:8000"

# 1. Health check
# Test the /health endpoint to check if the API is running
echo "\n--- /health ---"
curl -s $API_URL/health | jq  # Pretty-print JSON response

# 2. Model info
# Test the /model_info endpoint to get loaded model metadata
echo "\n--- /model_info ---"
curl -s $API_URL/model_info | jq

# 3. Predict survival (single)
# Test the /predict_survival endpoint with a single passenger's data
echo "\n--- /predict_survival ---"
curl -s -X POST "$API_URL/predict_survival" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 20,
    "Fare": 80,
    "Sex": "male",
    "SibSp": 1,
    "Parch": 0,
    "Pclass": 2,
    "Embarked": "S"
  }' | jq

# 4. Predict survival batch
# Test the /predict_survival_batch endpoint with a batch of passengers
echo "\n--- /predict_survival_batch ---"
curl -s -X POST "$API_URL/predict_survival_batch" \
  -H "Content-Type: application/json" \
  -d '[
    {"Age": 20, "Fare": 80, "Sex": "male", "SibSp": 1, "Parch": 0, "Pclass": 2, "Embarked": "S"},
    {"Age": 35, "Fare": 100, "Sex": "female", "SibSp": 0, "Parch": 1, "Pclass": 1, "Embarked": "C"}
  ]' | jq

# 5. Predict with all models
# Test the /predict_with_all_models endpoint for both models' predictions
echo "\n--- /predict_with_all_models ---"
curl -s -X POST "$API_URL/predict_with_all_models" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 28,
    "Fare": 60,
    "Sex": "female",
    "SibSp": 0,
    "Parch": 0,
    "Pclass": 3,
    "Embarked": "Q"
  }' | jq

# 6. Predict survival by version
# Test the /predict_survival_by_version endpoint with explicit model version/alias
echo "\n--- /predict_survival_by_version ---"
curl -s -X POST "$API_URL/predict_survival_by_version" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "TitanicEnsembleModel",
    "version_or_alias": "staging",
    "Age": 40,
    "Fare": 120,
    "Sex": "male",
    "SibSp": 2,
    "Parch": 1,
    "Pclass": 1,
    "Embarked": "C"
  }' | jq 