from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent
DATA_PROCESSED = REPO_ROOT / "data_processed"
TABLES_DIR = DATA_PROCESSED / "paper_tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def participant_bootstrap_ci(y_true, y_pred, y_prob, participant_ids, n_boot=1000, seed=42):
    """Compute 95% bootstrap CIs by resampling unique participants with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    pids = np.asarray(participant_ids)
    unique_pids = np.unique(pids)

    pid_to_indices = {pid: np.where(pids == pid)[0] for pid in unique_pids}

    bal_accs = []
    aucs = []

    for _ in range(n_boot):
        sampled_pids = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_indices[pid] for pid in sampled_pids])

        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        ypr_b = y_prob[idx]

        bal_accs.append(balanced_accuracy_score(yt_b, yp_b))
        if len(np.unique(yt_b)) > 1:
            aucs.append(roc_auc_score(yt_b, ypr_b))

    bal_ci = np.percentile(bal_accs, [2.5, 97.5])
    auc_ci = np.percentile(aucs, [2.5, 97.5]) if aucs else [np.nan, np.nan]
    return bal_ci, auc_ci


def main():
    features_df = pd.read_csv(DATA_PROCESSED / "slh_features.csv")
    pids = features_df["participant_id"].values

    model_files = {
        "Random Forest": "rf_results.pkl",
        "SVM": "svm_results.pkl",
    }

    rows = []
    for model_name, fname in model_files.items():
        path = DATA_PROCESSED / fname
        if not path.exists():
            print(f"[SKIP] {fname} not found")
            continue

        res = joblib.load(path)
        fold_scores = res[0]
        y_true = res[1]
        y_pred = res[2]
        y_prob = res[3]

        bal_acc = balanced_accuracy_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_prob)
        bal_ci, auc_ci = participant_bootstrap_ci(y_true, y_pred, y_prob, pids)

        rows.append({
            "Model": model_name,
            "Outer Fold Mean Score": round(float(np.mean(fold_scores)), 4),
            "Outer Fold SD": round(float(np.std(fold_scores, ddof=1)), 4),
            "OOF Balanced Accuracy": round(float(bal_acc), 4),
            "Bal Acc 95% CI Low": round(float(bal_ci[0]), 4),
            "Bal Acc 95% CI High": round(float(bal_ci[1]), 4),
            "OOF ROC-AUC": round(float(roc_auc), 4),
            "ROC-AUC 95% CI Low": round(float(auc_ci[0]), 4),
            "ROC-AUC 95% CI High": round(float(auc_ci[1]), 4),
        })

    table1 = pd.DataFrame(rows)
    out_path = TABLES_DIR / "table1_model_performance.csv"
    table1.to_csv(out_path, index=False)
    print(f"Saved {out_path}:\n")
    print(table1.to_string(index=False))


if __name__ == "__main__":
    main()