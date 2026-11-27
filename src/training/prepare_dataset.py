from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Load the V1 dataset metadata
metadata = pd.read_csv(DATA_DIR / "v1_metadata.csv")

# Split 1: Separating test set
splitter = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter.split(
        metadata,
        metadata["ADMIN"],
        groups=metadata["sequence"]
    )
)

train_val = metadata.iloc[train_val_idx]

# Split 2: Separating the training and validation sets
splitter = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        train_val,
        train_val["ADMIN"],
        groups=train_val["sequence"]
    )
)

# Convert indices back to the original metadata positions
train_idx = train_val_idx[train_idx]
val_idx = train_val_idx[val_idx]

# Create the three datasets
train_data = metadata.iloc[train_idx].copy()
val_data = metadata.iloc[val_idx].copy()
test_data = metadata.iloc[test_idx].copy()

# Raise an AssertionError if there is any overlap between sequences
assert set(train_data["sequence"]).isdisjoint(val_data["sequence"])
assert set(train_data["sequence"]).isdisjoint(test_data["sequence"])
assert set(val_data["sequence"]).isdisjoint(test_data["sequence"])

print(
    pd.DataFrame({
        "Train": train_data["ADMIN"].value_counts(),
        "Validation": val_data["ADMIN"].value_counts(),
        "Test": test_data["ADMIN"].value_counts()
    }).fillna(0).astype(int)
)

# Save the three datasets
train_data.to_csv(DATA_DIR / "train.csv", index=False)
val_data.to_csv(DATA_DIR / "validation.csv", index=False)
test_data.to_csv(DATA_DIR / "test.csv", index=False)

print("Datasets prepared and saved successfully!")