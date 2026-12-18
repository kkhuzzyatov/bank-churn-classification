import pandas as pd
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "train.csv")

df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    dtype=int
)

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

df["NumericScore"] = 0.0
df["CategoricalScore"] = 0.0

# Numerical score
for feature, weight in weights.items():
    normalized = (
        (df[feature] - df[feature].mean())
        / df[feature].std()
    )

    df["NumericScore"] += normalized * weight

# Categorical score
for feature in df.columns:
    if feature.startswith(("Geography_", "Gender_")):
        weight = df[feature].corr(df["Exited"])

        if pd.isna(weight):
            continue

        normalized = (
            (df[feature] - df[feature].mean())
            / df[feature].std()
        )

        df["CategoricalScore"] += normalized * weight

# Optimize categorical influence and threshold
best_accuracy = 0
best_threshold = 0
best_alpha = 0

for alpha in np.arange(0, 2.01, 0.1):

    score = (
        df["NumericScore"]
        + alpha * df["CategoricalScore"]
    )

    for threshold in np.arange(-1, 2, 0.01):
        predictions = (score >= threshold).astype(int)
        accuracy = (predictions == df["Exited"]).mean()

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
            best_alpha = alpha

print(f"Best alpha: {best_alpha:.2f}")
print(f"Best threshold: {best_threshold:.2f}")
print(f"Best accuracy: {best_accuracy:.2%}")

# Best alpha: 0.40
# Best threshold: 0.71
# Best accuracy: 82.39%