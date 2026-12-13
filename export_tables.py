from pathlib import Path
import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DATA_PROCESSED = REPO_ROOT / "data_processed"
TABLES_DIR = DATA_PROCESSED / "paper_tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ablation_df = pd.read_csv(DATA_PROCESSED / "master_feature_group_ablation.csv")
group_order = [
    "Knee only",
    "Hip only",
    "Knee + hip",
    "Lower body",
    "Trunk and pelvis only",
    "Whole body",
]
model_order = ["Logistic Regression", "SVM", "Random Forest"]

ablation_df["Model"] = pd.Categorical(ablation_df["Model"], categories=model_order, ordered=True)
ablation_df["Feature group"] = pd.Categorical(
    ablation_df["Feature group"], categories=group_order, ordered=True
)
table3 = ablation_df.sort_values(["Model", "Feature group"]).reset_index(drop=True)
table3.to_csv(TABLES_DIR / "table3_feature_group_ablation.csv", index=False)

pivot_bal_acc = table3.pivot(index="Feature group", columns="Model", values="Balanced accuracy")
pivot_auc = table3.pivot(index="Feature group", columns="Model", values="ROC-AUC")
print("balanced accuracy by feature group ")
print(pivot_bal_acc.to_string())
print("\nROC-AUC by feature group")
print(pivot_auc.to_string())

comp_df = pd.read_csv(DATA_PROCESSED / "model_feature_comparison.csv")
comp_df.to_csv(TABLES_DIR / "table4_top_features.csv", index=False)
print("\nsaved table3 and table4 to:", TABLES_DIR)

for name in ["rf_results.pkl", "svm_results.pkl"]:
    pkl_path = DATA_PROCESSED / name
    obj = joblib.load(pkl_path)
    print(f"\n{name} type: {type(obj)}")
    if isinstance(obj, dict):
        print("Keys:", list(obj.keys()))