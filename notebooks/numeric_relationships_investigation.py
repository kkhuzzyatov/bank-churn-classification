import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "train.csv")

# Select numerical columns and exclude identifiers
numeric_df = df.select_dtypes(include="number").drop(
    columns=["id", "CustomerId"],
    errors="ignore"
)

# Calculate correlation with the target variable
correlations = numeric_df.corr()["Exited"].drop("Exited")

# Sort by absolute correlation strength
correlations = correlations.sort_values(
    key=abs, ascending=False
)

print(correlations.to_string())

# Age                0.340768
# NumOfProducts     -0.214554
# IsActiveMember    -0.210237
# Balance            0.129743
# CreditScore       -0.027383
# HasCrCard         -0.022141
# Tenure            -0.019565
# EstimatedSalary    0.018827