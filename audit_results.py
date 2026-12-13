from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*`probability` parameter was deprecated.*",
    category=FutureWarning,
)

REPO_ROOT = Path(__file__).resolve().parent
DATA_PROCESSED = REPO_ROOT / "data_processed"

print("files currently in data_processed")
for f in sorted(DATA_PROCESSED.iterdir()):
    print(f" - {f.name}")


def audit_dataset_counts(features_filename="slh_features.csv"):
    """verify total trials, participant counts, class balance, and subgroups"""
    path = DATA_PROCESSED / features_filename
    if not path.exists():
        print(f"\nMISSING {features_filename} not found in {DATA_PROCESSED}")
        return None

    df = pd.read_csv(path)
    print(f"\n dataset audit ({features_filename})")
    print(f"total rows (trials): {len(df)}")
    print(f"total columns: {df.shape[1]}")

    for col in ["participant_id", "subject", "participant", "group_id"]:
        if col in df.columns:
            print(f"unique participants ({col}): {df[col].nunique()}")

    for col in ["fatigue", "label", "target", "y", "condition"]:
        if col in df.columns:
            print(f"class balance ({col}):\n{df[col].value_counts(dropna=False)}")

    for col in ["group", "acl_group", "cohort"]:
        if col in df.columns:
            print(f"subgroup counts ({col}):\n{df[col].value_counts(dropna=False)}")

    missing_cols = df.columns[df.isna().any()].tolist()
    print(f"columns with NaNs: {len(missing_cols)}")
    return df


def audit_ablation_results(ablation_filename="master_feature_group_ablation.csv"):
    """verify all 3 models x 6 feature groups are complete with no NaNs"""
    path = DATA_PROCESSED / ablation_filename
    if not path.exists():
        print(f"\nMISSING {ablation_filename} not found in {DATA_PROCESSED}")
        return None

    df = pd.read_csv(path)
    print(f"\nfeature-group ablation audit ({ablation_filename})")
    print(f"total rows: {len(df)} (expect 18 for 3 models x 6 groups)")
    print(f"any NaNs: {df.isna().any().any()}")

    if "Model" in df.columns and "Feature group" in df.columns:
        counts = df.groupby("Model")["Feature group"].count()
        print("groups completed per model:\n", counts)

    print("\npreview:")
    print(df.to_string(index=False))
    return df


def audit_feature_comparison(comp_filename="model_feature_comparison.csv"):
    """verify top feature comparison table across LR, RF, and SVM."""
    path = DATA_PROCESSED / comp_filename
    if not path.exists():
        print(f"\n[MISSING] {comp_filename} not found in {DATA_PROCESSED}")
        return None

    df = pd.read_csv(path)
    print(f"\nfeature comparison audit ({comp_filename})")
    print(f"any NaNs: {df.isna().any().any()}")
    print(df.to_string(index=False))
    return df


def main():
    audit_dataset_counts()
    audit_ablation_results()
    audit_feature_comparison()


if __name__ == "__main__":
    main()