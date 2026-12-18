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
    "IsActiveMember": -0.210237,
    "Balance": 0.129743,
    "CreditScore": -0.027383,
    "HasCrCard": -0.022141,
    "Tenure": -0.019565,
    "EstimatedSalary": 0.018827
}

df["LinearNumericScore"] = 0.0
df["CategoricalScore"] = 0.0

# Numerical score
for feature, weight in weights.items():
    normalized = (
        (df[feature] - df[feature].mean())
        / df[feature].std()
    )

    df["LinearNumericScore"] += normalized * weight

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

# Nonlinear score for NumOfProducts
product_scores = df.groupby("NumOfProducts")["Exited"].mean()

df["NumOfProductsScore"] = df["NumOfProducts"].map(product_scores)

df["NumOfProductsScore"] = (
    (df["NumOfProductsScore"] - df["NumOfProductsScore"].mean())
    / df["NumOfProductsScore"].std()
)

# Optimize
best_accuracy = 0
best_threshold = 0
best_alpha = 0
best_beta = 0

for alpha in np.arange(0, 2.01, 0.1):
    for beta in np.arange(0, 2.01, 0.1):

        score = (
            beta * df["LinearNumericScore"]
            + alpha * df["CategoricalScore"]
            + df["NumOfProductsScore"]
        )

        for threshold in np.arange(-1, 2, 0.01):

            predictions = (score >= threshold).astype(int)
            accuracy = (predictions == df["Exited"]).mean()

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
                best_alpha = alpha
                best_beta = beta

print(f"Best alpha: {best_alpha:.2f}")
print(f"Best beta: {best_beta:.2f}")
print(f"Best threshold: {best_threshold:.2f}")
print(f"Best accuracy: {best_accuracy:.2%}")

# Best alpha: 0.50
# Best beta: 1.50
# Best threshold: 1.50
# Best accuracy: 84.17%