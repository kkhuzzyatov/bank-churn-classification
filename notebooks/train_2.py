import pandas as pd
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "train.csv")

# Feature multipliers
weights = {
    "Age": 0.340768,
    "NumOfProducts": -0.214554,
    "IsActiveMember": -0.210237,
    "Balance": 0.129743,
    "CreditScore": -0.027383,
    "HasCrCard": -0.022141,
    "Tenure": -0.019565,
    "EstimatedSalary": 0.018827
}

df["Score"] = 0.0

for feature, weight in weights.items():
    normalized = (
        (df[feature] - df[feature].mean())
        / df[feature].std()
    )

    df["Score"] += normalized * weight

df["PredictedExited"] = (df["Score"] >= 0).astype(int)

best_accuracy = 0
best_threshold = 0

for threshold in np.arange(-1, 2, 0.01):
    predictions = (df["Score"] >= threshold).astype(int)
    accuracy = (predictions == df["Exited"]).mean()

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_threshold = threshold

print(f"Best threshold: {best_threshold:.2f}")
print(f"Best accuracy: {best_accuracy:.2%}")

# Best threshold: 0.65
# Best accuracy: 81.81%