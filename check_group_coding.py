from pathlib import Path
import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DATA_RAW = REPO_ROOT / "data_raw"
DATA_PROCESSED = REPO_ROOT / "data_processed"

print("check .pkl and .csv files in data_processed")
for p in sorted(DATA_PROCESSED.glob("*")):
  print(" ", p.name)

print("\ncheck group coding in slh_features.csv")
slh = pd.read_csv(DATA_PROCESSED / "slh_features.csv")
print("slh_features shape:", slh.shape)
print("group value counts:\n", slh["group"].value_counts(dropna=False))
print(
    "unique participants per group:\n", slh.groupby("group")["participant_id"].nunique()
)

print("\ncheck participant_log.xlsx (if present)")
for candidate in [
    DATA_RAW / "participants" / "participant_log.xlsx",
    DATA_RAW / "participant_log.xlsx",
]:
  if candidate.exists():
    plog = pd.read_excel(candidate)
    print("Loaded:", candidate)
    print("Columns:", plog.columns.tolist())
    print(plog.head(6).to_string(index=False))
    break
else:
  print("participant_log.xlsx not found at expected paths; checking all xlsx in data_raw:")
  for x in DATA_RAW.rglob("*.xlsx"):
    print(" ", x.relative_to(REPO_ROOT))