import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "train.csv")

print(df.groupby("NumOfProducts")["Exited"].agg(["mean", "count"]))

#                    mean  count
# NumOfProducts                 
# 1              0.347119  77374
# 2              0.060422  84291
# 3              0.882516   2894
# 4              0.875789    475