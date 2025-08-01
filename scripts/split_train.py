import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
GROUNDTRUTH_CSV = os.path.join(DATA_DIR, 'groundtruth.csv')

# Load data
if not os.path.exists(TRAIN_CSV):
    raise FileNotFoundError(f"train.csv not found in {DATA_DIR}")

df = pd.read_csv(TRAIN_CSV)

# Split data (80% train, 20% groundtruth)
train_df, groundtruth_df = train_test_split(df, test_size=0.2, random_state=42)

# Save splits
train_df.to_csv(TRAIN_CSV, index=False)
groundtruth_df.to_csv(GROUNDTRUTH_CSV, index=False)

print(f"Train split saved to {TRAIN_CSV}")
print(f"Groundtruth split saved to {GROUNDTRUTH_CSV}") 