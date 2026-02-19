import pandas as pd

DATA_PATH = "data/policies.csv"

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig",
    sep=";",
    engine="python"
)

print("[OK] Loaded dataset:", df.shape)
print("[OK] Columns:", df.columns.tolist())
print(df.head(2))
