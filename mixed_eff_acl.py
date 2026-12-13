from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent
DATA_PROCESSED = REPO_ROOT / "data_processed"
TABLES_DIR = DATA_PROCESSED / "paper_tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

NON_FEATURE_COLS = {
    "participant_id",
    "participant_idx",
    "subject",
    "participant",
    "trial_id",
    "trial",
    "trial_idx",
    "trial_number",
    "file",
    "fatigued",
    "fatigue",
    "label",
    "target",
    "y",
    "condition",
    "group",
    "acl_group",
    "cohort",
    "jump_type",
    "jump",
    "leg_side",
    "leg_col",
    "side",
}


def resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """return the first matching column name from candidates"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def to_binary_numeric(series: pd.Series) -> pd.Series:
    """convert boolean, string, or numeric binary columns cleanly to float/int 0/1"""
    if series.dtype == bool or str(series.dtype) == "boolean":
        return series.astype(int)
    if series.dtype == object or str(series.dtype).startswith("string"):
        cleaned = series.astype(str).str.strip().str.lower()
        mapping = {
            "false": 0,
            "true": 1,
            "0": 0,
            "1": 1,
            "non-fatigued": 0,
            "fatigued": 1,
            "control": 0,
            "acl": 1,
        }
        mapped = cleaned.map(mapping)
        if mapped.notna().all():
            return mapped.astype(int)
    return pd.to_numeric(series, errors="coerce")


def build_formula(feature_col: str, fatigue_col: str, acl_col: str, df: pd.DataFrame) -> str:
    """Build mixed-effects formula with fatigue * acl_group interaction and optional covariates."""
    rhs_terms = [f"{fatigue_col} * {acl_col}"]
    jump_col = resolve_column(df, ["jump_type", "jump"])
    side_col = resolve_column(df, ["leg_side", "side"])

    if jump_col and df[jump_col].nunique(dropna=True) > 1:
        rhs_terms.append(f"C({jump_col})")
    if side_col and df[side_col].nunique(dropna=True) > 1:
        rhs_terms.append(f"C({side_col})")

    return f"{feature_col} ~ " + " + ".join(rhs_terms)


def extract_term_stats(result, term_name: str) -> dict:
    """Extract estimate, SE, 95% CI, and p-value for a model term safely."""
    if term_name not in result.params.index:
        return {
            "estimate": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_raw": np.nan,
        }

    est = float(result.params[term_name])
    se = float(result.bse[term_name])
    ci = result.conf_int().loc[term_name]
    p_val = float(result.pvalues[term_name])
    return {
        "estimate": est,
        "se": se,
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_raw": p_val,
    }


def main() -> None:
    features_path = DATA_PROCESSED / "slh_features.csv"
    df = pd.read_csv(features_path)

    pid_col = resolve_column(df, ["participant_id", "subject", "participant"])
    fatigue_col = resolve_column(df, ["fatigued", "fatigue", "condition", "label", "target", "y"])
    acl_col = resolve_column(df, ["acl_group", "group", "cohort"])

    if not pid_col or not fatigue_col or not acl_col:
        raise ValueError(
            f"Missing required columns. Found: pid={pid_col}, fatigue={fatigue_col}, acl={acl_col}"
        )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in NON_FEATURE_COLS]

    work_df = df.copy()
    work_df[fatigue_col] = to_binary_numeric(work_df[fatigue_col])
    work_df[acl_col] = pd.to_numeric(work_df[acl_col], errors="coerce")

    interaction_term = f"{fatigue_col}:{acl_col}"
    records = []
    converged_count = 0

    for feat in feature_cols:
        formula = build_formula(feat, fatigue_col, acl_col, work_df)
        try:
            model = smf.mixedlm(formula=formula, data=work_df, groups=work_df[pid_col])
            res = model.fit(reml=True, method="lbfgs", maxiter=200)
            if not res.converged:
                res = model.fit(reml=True, method="powell", maxiter=500)
        except Exception as exc:
            print(f"[WARN] Failed on {feat}: {exc}")
            continue

        if res.converged:
            converged_count += 1

        f_stats = extract_term_stats(res, fatigue_col)
        a_stats = extract_term_stats(res, acl_col)
        i_stats = extract_term_stats(res, interaction_term)

        records.append({
            "feature": feat,
            "converged": bool(res.converged),
            "fatigue_est": f_stats["estimate"],
            "fatigue_se": f_stats["se"],
            "fatigue_ci_low": f_stats["ci_low"],
            "fatigue_ci_high": f_stats["ci_high"],
            "fatigue_p_raw": f_stats["p_raw"],
            "acl_est": a_stats["estimate"],
            "acl_se": a_stats["se"],
            "acl_ci_low": a_stats["ci_low"],
            "acl_ci_high": a_stats["ci_high"],
            "acl_p_raw": a_stats["p_raw"],
            "interaction_est": i_stats["estimate"],
            "interaction_se": i_stats["se"],
            "interaction_ci_low": i_stats["ci_low"],
            "interaction_ci_high": i_stats["ci_high"],
            "interaction_p_raw": i_stats["p_raw"],
        })

    results_df = pd.DataFrame(records)

    for prefix in ["fatigue", "acl", "interaction"]:
        raw_col = f"{prefix}_p_raw"
        valid_mask = results_df[raw_col].notna()
        q_vals = np.full(len(results_df), np.nan)
        rej_vals = np.zeros(len(results_df), dtype=bool)

        if valid_mask.sum() > 0:
            reject, p_corr, _, _ = multipletests(
                results_df.loc[valid_mask, raw_col].values,
                alpha=0.05,
                method="fdr_bh",
            )
            q_vals[valid_mask] = p_corr
            rej_vals[valid_mask] = reject

        results_df[f"{prefix}_p_fdr"] = q_vals
        results_df[f"{prefix}_sig_fdr_05"] = rej_vals

    results_df = results_df.sort_values("interaction_p_raw", ascending=True).reset_index(drop=True)
    out_path = TABLES_DIR / "table7_mixed_effects_results.csv"
    results_df.to_csv(out_path, index=False)

    print(f"Fitted {len(results_df)} features ({converged_count} converged). Saved to {out_path}\n")
    print("Top 10 features ranked by raw fatigued x group interaction p-value:")
    cols_to_show = [
        "feature",
        "fatigue_est",
        "fatigue_p_fdr",
        "acl_est",
        "acl_p_fdr",
        "interaction_est",
        "interaction_p_raw",
        "interaction_p_fdr",
        "interaction_sig_fdr_05",
    ]
    print(results_df[cols_to_show].head(10).to_string(index=False))


if __name__ == "__main__":
    main()