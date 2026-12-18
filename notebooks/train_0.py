import pandas as pd
from pathlib import Path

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

# Calculate weighted score
df["Score"] = 0.0

for feature, weight in weights.items():
    df["Score"] += df[feature] * weight

# Predict Exited
df["PredictedExited"] = (df["Score"] >= 0).astype(int)

# Calculate prediction accuracy
accuracy = (df["PredictedExited"] == df["Exited"]).mean()

print(f"Accuracy: {accuracy:.2%}")

# Accuracy: 21.18%