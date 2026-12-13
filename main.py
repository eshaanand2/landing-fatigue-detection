# file was transferred to github from google colab on 12/4/26

from pathlib import Path

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import loadmat
import joblib
import sys
import subprocess

from sklearn.model_selection import GroupKFold, GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report,
    make_scorer
)
from sklearn.base import clone

BASE = str(Path(__file__).resolve().parent) + "/"

os.makedirs(f"{BASE}data_processed", exist_ok=True)
os.makedirs(f"{BASE}figures", exist_ok=True)

IC_WINDOW_INDEX = 75

# print("Loading processed datasets...")
# features_df = pd.read_csv(f"{BASE}data_processed/slh_features.csv")
# #participants_df = pd.read_csv(DATA_PROCESSED / "participants_clean.csv")

# features_df["sub"] = features_df["sub"].astype(str).str.strip()
# #participants_df["participant_id"] = participants_df["participant_id"].astype(str).str.strip()

# print(f"Feature Table Loaded: {features_df.shape[0]} rows, {features_df.shape[1]} columns.")
# #print(f"Participants Loaded: {participants_df.shape[0]} participants.")

raw = pd.read_excel(
    f"{BASE}data_raw/participant_log.xlsx",
    header=None
)
print(raw.shape)
mask = raw[0].astype(str).str.strip().str.contains("group", case=False, na=False)
group_label_rows = raw[mask].index.tolist()
print(group_label_rows)
def extract_block(raw_df, label_row_idx, next_label_row_idx):
    header_row_idx = label_row_idx + 1
    data_start_idx = label_row_idx + 2
    data_end_idx = next_label_row_idx

    block = raw_df.iloc[data_start_idx:data_end_idx].copy()
    block.columns = [f"col_{i}" for i in range(block.shape[1])]
    block = block.dropna(how="all")
    return block

control_block = extract_block(raw, group_label_rows[0], group_label_rows[1])
acl_block = extract_block(raw, group_label_rows[1], len(raw))

participants = pd.concat([control_block, acl_block], ignore_index=True)
print(participants.shape)
header_row = raw.iloc[group_label_rows[0] + 1]
for i, val in enumerate(header_row):
    print(f"col_{i}:", repr(val))
acl_header_row = raw.iloc[group_label_rows[1] + 1]
for i, val in enumerate(acl_header_row):
    print(f"col_{i}:", repr(val))

participant_column_names = {
    "col_0": "participant_id",
    "col_1": "group",         # 1 = ACL, 2 = control
    "col_2": "sex",         # 1 = female, 2 = male
    "col_3": "age",
    "col_4": "height_m",
    "col_5": "weight_kg",
    "col_6": "bmi",
    "col_7": "leg_length_cm",
    "col_8": "half_leg_length_cm",
    "col_9": "jump_height_pre_cm",
    "col_10": "jump_height_post_cm",
    "col_11": "criterion_20pct_drop",
    "col_12": "criterion_10pct_drop_borg5",
    "col_13": "borg_pre",
    "col_14": "borg_post",
    "col_15": "leg_dominance",          # 1 = right, 2 = left
    "col_16": "fatigued_leg",         # 1 = right, 2 = left (injured leg for acl group)
    "col_17": "activity_days_per_week",
    "col_18": "activity_duration_min",
    "col_19": "main_activity",
    "col_20": "acl_injury_side",          # 1 = right, 2 = left, nan for control
    "col_21": "course_of_injury",
    "col_22": "reconstruction",         # 1 = yes, 2 = no
    "col_23": "graft_type",
    "col_24": "meniscectomy",         # 1 = yes, 2 = no
    "col_25": "year_of_injury",
    "col_26": "time_since_injury_years",
    "col_27": "time_since_injury_months",
    "col_28": "activity_level_regained",          # 1 = yes, 2 = no
    "col_29": "rehab_duration_months",
    "col_30": "physio_session_duration_min",
}

participants = participants.rename(columns=participant_column_names)
print(participants.columns.tolist())
participants.head()

# GROUP CODING CHECK (chatgpt 11/25/26)
SLH_metadata_right = pd.read_excel(
    f"{BASE}data_raw/labeling_SLH_right.xlsx"
)

SLH_metadata_left = pd.read_excel(
    f"{BASE}data_raw/labeling_SLH_left.xlsx"
)
print("Participant log group values:")
print(participants["group"].value_counts(dropna=False))

print("\nSLH right metadata group values:")
print(
    SLH_metadata_right[
        "group (1= controlgroup) (2=ACLgroup) "
    ].value_counts(dropna=False)
)

print("\nSLH left metadata group values:")
print(
    SLH_metadata_left[
        "group (1= controlgroup) (2=ACLgroup) "
    ].value_counts(dropna=False)
)

#number of ACL and control participants
print(participants["group"].value_counts())
#number by sex, crossed with group
print(participants.groupby("group")["sex"].value_counts())
#age, height, weight, BMI — mean/std by group
continuous_vars = ["age", "height_m", "weight_kg", "bmi"]
summary_continuous = participants.groupby("group")[continuous_vars].agg(["mean", "std"])
print(summary_continuous)
#dominant leg
print(participants["leg_dominance"].value_counts())
#injured leg (ACL group only)
acl_only = participants[participants["group"] == 1]
print(acl_only["acl_injury_side"].value_counts())
#jump height pre/post fatigue
jump_vars = ["jump_height_pre_cm", "jump_height_post_cm"]
summary_jump = participants.groupby("group")[jump_vars].agg(["mean", "std"])
print(summary_jump)
#BORG pre/post
borg_vars = ["borg_pre", "borg_post"]
summary_borg = participants.groupby("group")[borg_vars].agg(["mean", "std"])
print(summary_borg)

SLH_metadata_right = pd.read_excel(
    f"{BASE}/data_raw/labeling_SLH_right.xlsx"
)
print(SLH_metadata_right.columns.tolist())
SLH_metadata_right.head()

SLH_metadata_left = pd.read_excel(
    f"{BASE}data_raw/labeling_SLH_left.xlsx"
)

print(SLH_metadata_left.columns.tolist())
SLH_metadata_left.head()

SLH_metadata_right["group (1= controlgroup) (2=ACLgroup) "] = SLH_metadata_right["group (1= controlgroup) (2=ACLgroup) "].map({1: "control", 2: "ACL"})

SLH_metadata_right["SLH_id"] = (
    SLH_metadata_right["sub"].astype(str)
    + "_"
    + SLH_metadata_right["jump"].astype(str)
    + "_"
    + SLH_metadata_right["trial (0=nonfatigued; 1= fatigued) "].astype(str)
    + "_"
    + SLH_metadata_right["leg (0=right; 1=left) "].astype(str)
    + "_"
    + SLH_metadata_right.groupby(["sub", "trial (0=nonfatigued; 1= fatigued) "]).cumcount().astype(str)
)

SLH_metadata_left["group (1= controlgroup) (2=ACLgroup) "] = SLH_metadata_left["group (1= controlgroup) (2=ACLgroup) "].map({1: "control", 2: "ACL"})

SLH_metadata_left["SLH_id"] = (
    SLH_metadata_left["sub"].astype(str)
    + "_"
    + SLH_metadata_left["jump"].astype(str)
    + "_"
    + SLH_metadata_left["trial (0=nonfatigued; 1= fatigued) "].astype(str)
    + "_"
    + SLH_metadata_left["leg (0=right; 1=left) "].astype(str)
    + "_"
    + SLH_metadata_left.groupby(["sub", "trial (0=nonfatigued; 1= fatigued) "]).cumcount().astype(str)
)
assert not SLH_metadata_left["SLH_id"].duplicated().any()

mat_data = loadmat(
    f"{BASE}/data_raw/SLH.mat",
    simplify_cells=True
)

print(mat_data.keys())

for key, value in mat_data.items():
    if not key.startswith("__"):
        print(key, type(value))

slh = mat_data['SLH']
print(slh.shape)
print(slh.dtype)

print(type(slh[0]))

cell = slh[0, 0]
print(type(cell))
print(cell._fieldnames)

inner = cell.SLH
print(type(inner))
print(inner._fieldnames)

sub_data = inner.sub_data
print(type(sub_data))
print(sub_data.shape)
print(sub_data.dtype)

trial = sub_data[0]
print(type(trial))
print(trial._fieldnames)

ja = trial.Joint_Angles
print(type(ja))
print(ja.shape)
print(ja.dtype)

ik_labels = pd.read_excel(f"{BASE}/data_raw/IK_column_labels.xlsx")
print(ik_labels.shape)
column_names = ik_labels.iloc[10].tolist()
print(column_names)

angle_columns = {
    "knee_flexion": {"r": "knee_angle_r", "l": "knee_angle_l"},
    "knee_abduction": {"r": "knee_adduction_r", "l": "knee_adduction_l"},
    "knee_rotation": {"r": "knee_rotation_r", "l": "knee_rotation_l"},
    "hip_flexion": {"r": "hip_flexion_r", "l": "hip_flexion_l"},
    "hip_abduction": {"r": "hip_adduction_r", "l": "hip_adduction_l"},
    "hip_rotation": {"r": "hip_rotation_r", "l": "hip_rotation_l"},
    "ankle_flexion": {"r": "ankle_angle_r", "l": "ankle_angle_l"},
    "trunk_flexion": "lumbar_extension",
    "trunk_bending": "lumbar_bending",
    "trunk_rotation": "lumbar_rotation",
    "pelvis_tilt": "pelvis_tilt",
    "pelvis_list": "pelvis_list",
    "pelvis_rotation": "pelvis_rotation",
}

for i in range(6):
    t = sub_data[i]
    print(f"trial {i}: IC = {t.IC}, total length = {t.Joint_Angles.shape[0]}")

window_before = 75
window_after = 75

problem_trials = []
skipped = []

for p in range(slh.shape[0]):
    for c in range(slh.shape[1]):
        cell = slh[p, c]
        if not hasattr(cell, "SLH"):
            skipped.append((p, c, None, "fully_missing_participant"))
            continue

        trials = cell.SLH.sub_data
        for t_idx, trial in enumerate(trials):
            ja = trial.Joint_Angles
            if ja.ndim != 2 or ja.shape[0] == 0:
                skipped.append((p, c, t_idx, "empty_trial"))
                continue

            ic = trial.IC
            length = ja.shape[0]

            if ic - window_before < 0 or ic + window_after > length:
                problem_trials.append((p, c, t_idx, ic, length))

print(f"Skipped (missing/empty): {len(skipped)}")
print(f"Problem trials (window out of bounds): {len(problem_trials)}")
print(problem_trials[:10])

records = []

#chatgpt 11/25/26
EXPECTED_COLUMNS = 44
EXPECTED_WINDOW_LENGTH = window_before + window_after

for p in range(slh.shape[0]):
    for c in range(slh.shape[1]):  # c: 0=left, 1=right
        cell = slh[p, c]
        if not hasattr(cell, "SLH"):
            continue

        trials = cell.SLH.sub_data
        for t_idx, trial in enumerate(trials):
          #chatgpt 11/25/26
            ja = np.asarray(trial.Joint_Angles)
            if ja.ndim != 2:
                continue
            if ja.shape[0] == 0:
                continue
            if ja.shape[1] != EXPECTED_COLUMNS:
                continue
            try:
                ic_value = float(np.asarray(trial.IC).squeeze())
            except (TypeError, ValueError):
                continue
            if not np.isfinite(ic_value):
                continue
            if not ic_value.is_integer():
                continue
            ic = int(ic_value)
            start_idx = ic - window_before
            end_idx = ic + window_after
            if start_idx < 0 or end_idx > ja.shape[0]:
                continue
            window = ja[start_idx:end_idx, :]
            if window.shape != (
                EXPECTED_WINDOW_LENGTH,
                EXPECTED_COLUMNS
            ):
                continue
            file_name = str(trial.File)
            records.append({
                "participant_idx": p,
                "leg_col": c,
                "trial_idx": t_idx,
                "file": file_name,
                "fatigued": file_name.lower().startswith("f_"),
                "window": window,
                "leg_side": "left" if c == 0 else "right"
            })

print(f"Total valid trials extracted: {len(records)}")
assert all(
    r["window"].shape == (150, 44)
    for r in records
)

for r in records:
  if r["leg_col"] == 0:
    r["leg_side"] = "left"
  else:
    r["leg_side"] = "right"

# checks from claude (11/16/2026)

# rec_df = pd.DataFrame(records)
# rec_df["sub"] = rec_df["participant_idx"] + 1

# n_right = SLH_metadata_right.groupby("sub").size().rename("meta_right_rows")
# n_left = SLH_metadata_left.groupby("sub").size().rename("meta_left_rows")
# leg_counts = rec_df.groupby(["sub", "leg_col"]).size().unstack(fill_value=0)
# leg_counts.columns = [f"leg_col_{c}" for c in leg_counts.columns]
# print(leg_counts.join(n_right).join(n_left).to_string())
# for lc in [0, 1]:
#     print("leg_col", lc, rec_df[rec_df["leg_col"] == lc]["file"].head(5).tolist())

# gcol = "group (1= controlgroup) (2=ACLgroup) "
# mg = SLH_metadata_right[["sub", gcol]].drop_duplicates().copy()
# mg["participant_id"] = mg["sub"].astype(int).apply(lambda x: f"sub{x:02d}")
# part = participants[["participant_id", "group"]].copy()
# part["participant_id"] = part["participant_id"].astype(str).str.strip()
# chk = mg.merge(part, on="participant_id")
# print(pd.crosstab(chk[gcol], chk["group"]))

# tcol = "trial (0=nonfatigued; 1= fatigued) "
# meta_f = pd.concat([SLH_metadata_right, SLH_metadata_left]).groupby("sub")[tcol].sum().rename("meta_fatigued")
# rec_f = rec_df.groupby("sub")["fatigued"].sum().rename("rec_fatigued")
# cmpf = pd.concat([meta_f, rec_f], axis=1)
# print(cmpf[cmpf["meta_fatigued"] != cmpf["rec_fatigued"]])

# print(rec_df[rec_df["fatigued"]].groupby(["sub", "leg_col"]).size().unstack(fill_value=0).head(10))

target_column_names = [
    "knee_angle_r", "knee_angle_l",
    "knee_adduction_r", "knee_adduction_l",
    "knee_rotation_r", "knee_rotation_l",
    "hip_flexion_r", "hip_flexion_l",
    "hip_adduction_r", "hip_adduction_l",
    "hip_rotation_r", "hip_rotation_l",
    "ankle_angle_r", "ankle_angle_l",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    "pelvis_tilt", "pelvis_list", "pelvis_rotation",
]

target_indices = [column_names.index(name) for name in target_column_names]

# claude check 11/16/2026

mirrored_column_names = ["pelvis_list", "lumbar_bending", "lumbar_rotation"]
mirrored_indices = [column_names.index(name) for name in mirrored_column_names]

pelvis_rot_idx = column_names.index("pelvis_rotation")
pelvis_heading = np.median([r["window"][window_before, pelvis_rot_idx] for r in records])
print("Pelvis heading offset removed:", round(pelvis_heading, 1))

for rec in records:
    if rec.get("sign_corrected", False):
        continue
    window = rec["window"].copy()
    window[:, pelvis_rot_idx] -= pelvis_heading
    if rec["leg_col"] == 0:
        window[:, mirrored_indices] *= -1
        window[:, pelvis_rot_idx] *= -1
    rec["window"] = window
    rec["sign_corrected"] = True

qc_records = []

for p in range(slh.shape[0]):
    for c in range(slh.shape[1]):
        cell = slh[p, c]

        if not hasattr(cell, "SLH"):
            qc_records.append({
                "participant_idx": p, "leg_col": c, "trial_idx": None,
                "array_present": False, "ic_valid": False,
                "shape_ok": None, "has_inf": None, "pct_missing": None,
                "constant_signal": None, "included": False,
                "exclusion_reason": "fully_missing_participant"
            })
            continue

        trials = cell.SLH.sub_data
        for t_idx, trial in enumerate(trials):
            ja = trial.Joint_Angles
            array_present = ja.ndim == 2 and ja.shape[0] > 0

            if not array_present:
                qc_records.append({
                    "participant_idx": p, "leg_col": c, "trial_idx": t_idx,
                    "array_present": False, "ic_valid": False,
                    "shape_ok": False, "has_inf": None, "pct_missing": None,
                    "constant_signal": None, "included": False,
                    "exclusion_reason": "empty_trial"
                })
                continue

            ic = trial.IC
            # ic_valid = isinstance(ic, (int, np.integer)) and 0 <= ic < ja.shape[0] (changed to below on 11/16/2026 (claude check))
            ic_valid = np.isscalar(ic) and float(ic).is_integer() and 0 <= ic < ja.shape[0]
            shape_ok = ja.shape[1] == 44
            has_inf = np.isinf(ja).any()
            pct_missing = np.isnan(ja).mean() * 100

            #chatgpt 11/25/26
            ja_targets = ja[:, target_indices]
            target_missing_pct = np.isnan(ja_targets).mean(axis=0) * 100
            max_target_missing_pct = np.max(target_missing_pct)
            col_std = np.nanstd(ja_targets, axis=0)
            constant_signal = bool(
              np.any(col_std < 1e-6)
            )
            all_missing = bool(
              np.isnan(ja_targets).all(axis=0).any()
            )

            window_ok = ic_valid and (ic - window_before >= 0) and (ic + window_after <= ja.shape[0])
            included = array_present and ic_valid and shape_ok and not has_inf and max_target_missing_pct < 5 and not constant_signal and not all_missing and window_ok

            qc_records.append({
                "participant_idx": p, "leg_col": c, "trial_idx": t_idx,
                "array_present": array_present, "ic_valid": ic_valid,
                "shape_ok": shape_ok, "has_inf": bool(has_inf),
                "pct_missing": round(pct_missing, 2),
                "constant_signal": constant_signal,
                "included": included,
                "exclusion_reason": None if included else "failed_qc_check"
            })

qc_df = pd.DataFrame(qc_records)
print(qc_df["included"].value_counts())
qc_df.head(20)

#from claude (11/16/2026)

MAX_ABS_ANGLE = 200  # degrees, if larger then glitch probably

keep = set(
    qc_df.loc[qc_df["included"], ["participant_idx", "leg_col", "trial_idx"]]
    .astype(int).itertuples(index=False, name=None)
)
n0 = len(records)
records = [r for r in records if (r["participant_idx"], r["leg_col"], r["trial_idx"]) in keep]
print(f"QC removed {n0 - len(records)} trials, {len(records)} remain")

n1 = len(records)
records = [r for r in records
           if np.nanmax(np.abs(r["window"][:, target_indices])) < MAX_ABS_ANGLE]
print(f"Angle sanity check removed {n1 - len(records)} more trials")

dt = 1 / 250

def angle_at_ic(x, ic_index_in_window):
    return x[ic_index_in_window]

def mean_after_contact(x, ic_index_in_window):
    return np.mean(x[ic_index_in_window:])

def min_angle(x):
    return np.min(x)

def max_angle(x):
    return np.max(x)

def rom(x):
    return np.max(x) - np.min(x)

def std_angle(x):
    return np.std(x)

def change_from_ic(x, ic_index_in_window):
    return x[-1] - x[ic_index_in_window]

def max_angular_velocity(x):
    velocities = np.abs(np.diff(x) / dt)
    return np.max(velocities)

def auc(x):
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return trap(x, dx=dt)

ic_window_index = window_before
paired_angles = {
    "knee_flexion": ("knee_angle_r", "knee_angle_l"),
    "knee_abduction": ("knee_adduction_r", "knee_adduction_l"),
    "knee_rotation": ("knee_rotation_r", "knee_rotation_l"),
    "hip_flexion": ("hip_flexion_r", "hip_flexion_l"),
    "hip_abduction": ("hip_adduction_r", "hip_adduction_l"),
    "hip_rotation": ("hip_rotation_r", "hip_rotation_l"),
    "ankle_flexion": ("ankle_angle_r", "ankle_angle_l"),
}

single_angles = {
    "trunk_flexion": "lumbar_extension",
    "trunk_bending": "lumbar_bending",
    "trunk_rotation": "lumbar_rotation",
    "pelvis_tilt": "pelvis_tilt",
    "pelvis_list": "pelvis_list",
    "pelvis_rotation": "pelvis_rotation",
}

feature_rows = []

for rec in records:
    row = {
        "participant_idx": rec["participant_idx"],
        "leg_col": rec["leg_col"],   # 0 = left, 1 = right
        "trial_idx": rec["trial_idx"],
        "file": rec["file"],
        "fatigued": rec["fatigued"],
    }

    tested_side = "right" if rec["leg_col"] == 1 else "left"

    for concept_name, (right_col, left_col) in paired_angles.items():
        col_name = right_col if tested_side == "right" else left_col
        col_idx = column_names.index(col_name)
        x = rec["window"][:, col_idx]

        row[f"{concept_name}_ic"] = angle_at_ic(x, ic_window_index)
        row[f"{concept_name}_rom"] = rom(x)
        row[f"{concept_name}_std"] = std_angle(x)
        row[f"{concept_name}_maxvel"] = max_angular_velocity(x)
        row[f"{concept_name}_change"] = change_from_ic(x, ic_window_index)
        row[f"{concept_name}_auc"] = auc(x)

    for concept_name, col_name in single_angles.items():
        col_idx = column_names.index(col_name)
        x = rec["window"][:, col_idx]

        row[f"{concept_name}_ic"] = angle_at_ic(x, ic_window_index)
        row[f"{concept_name}_rom"] = rom(x)
        row[f"{concept_name}_std"] = std_angle(x)
        row[f"{concept_name}_maxvel"] = max_angular_velocity(x)
        row[f"{concept_name}_change"] = change_from_ic(x, ic_window_index)
        row[f"{concept_name}_auc"] = auc(x)

    feature_rows.append(row)

feature_table = pd.DataFrame(feature_rows)
print(feature_table.shape)
feature_table.head()

#knee flexion maxval looks weird: 800 degrees!? might not be a problem but need to check

ic_cols = [c for c in feature_table.columns if c.endswith("_ic")]
print(feature_table.groupby("leg_col")[ic_cols].mean().T.round(2))

#chatgpt 11/25/26
feature_table["sub"] = (
    feature_table["participant_idx"] + 1
)
feature_table["participant_id"] = (
    feature_table["sub"]
    .map(lambda x: f"sub{int(x):02d}")
)
participants["participant_id"] = (
    participants["participant_id"]
    .astype(str)
    .str.strip()
)

duplicate_ids = participants[
    participants["participant_id"].duplicated(keep=False)
]

if not duplicate_ids.empty:
    print("WARNING: Duplicate participant IDs found:")
    print(duplicate_ids["participant_id"].tolist())

feature_table = feature_table.merge(
    participants[["participant_id", "group"]],
    on="participant_id",
    how="left",
    validate="many_to_one"
)

print("\nGroup counts:")
print(feature_table["group"].value_counts(dropna=False))

print("\nUnmatched participant IDs:")
print(
    feature_table.loc[
        feature_table["group"].isna(),
        "participant_id"
    ].unique()
)

assert feature_table["group"].notna().all(), (
    "Some feature rows could not be matched to participants."
)

# check = feature_table[feature_table["sub"] == 39]
# print(check[["sub", "leg_col", "trial_idx", "file", "fatigued"]])

# unmatched = feature_table[feature_table["group"].isna()]
# print(unmatched["sub"].unique())
# print(unmatched["participant_id"].unique())

# print(participants["participant_id"].apply(repr).unique()[:10])

# participants["participant_id"] = participants["participant_id"].str.strip()

# print(participants["participant_id"].apply(repr).unique()[:10])

# feature_table = feature_table.drop(columns=["group"], errors="ignore")

# feature_table = feature_table.merge(
#     participants[["participant_id", "group"]],
#     on="participant_id",
#     how="left"
# )

# print(feature_table["group"].value_counts())
# print(feature_table["group"].isna().sum())

feature_table.to_csv(f"{BASE}/data_processed/slh_features.csv", index=False)

trials_per_sub = feature_table.groupby("sub").size()
print("Trials per participant - summary stats:")
print(trials_per_sub.describe())
print("\nLowest trial counts:") # need to check against known exclusions
print(trials_per_sub.sort_values().head(10))

print("\nFatigued vs non-fatigued overall:")
print(feature_table["fatigued"].value_counts())

print("\nGroup counts:")
print(feature_table["group"].value_counts())

print("\nFatigue balance within each group:")
print(feature_table.groupby("group")["fatigued"].value_counts())

print("\nLeg side counts:")
print(feature_table["leg_col"].value_counts())

total_valid = len(feature_table)
expected_if_no_exclusions = 44 * 2 * 6
print(f"\nTotal valid trials: {total_valid}")
print(f"Expected with no exclusions: {expected_if_no_exclusions}")
print(f"Difference: {expected_if_no_exclusions - total_valid}") # excluded trials

print(feature_table[feature_table["sub"] == 40]["file"].tolist())
print(feature_table[feature_table["sub"] == 44]["file"].tolist())

# #mean centering for knee internal rotation -- decided to not go through with this based on means being v similar
# right_leg_trials = feature_table[feature_table["leg_col"] == 1]
# left_leg_trials = feature_table[feature_table["leg_col"] == 0]

# knee_rotation_features = [
#     "knee_rotation_ic", "knee_rotation_rom", "knee_rotation_std",
#     "knee_rotation_maxvel", "knee_rotation_change", "knee_rotation_auc"
# ]

# for feat in knee_rotation_features:
#     right_mean = right_leg_trials[feat].mean()
#     left_mean = left_leg_trials[feat].mean()
#     print(f"{feat}: right_mean={right_mean:.2f}, left_mean={left_mean:.2f}")

# feature_table["knee_rotation_centered"] = False

# for feat in knee_rotation_features:
#     right_mean = feature_table.loc[feature_table["leg_col"] == 1, feat].mean()
#     left_mean = feature_table.loc[feature_table["leg_col"] == 0, feat].mean()

#     feature_table.loc[feature_table["leg_col"] == 1, feat] -= right_mean
#     feature_table.loc[feature_table["leg_col"] == 0, feat] -= left_mean

# feature_table["knee_rotation_centered"] = True

# #verification:
# for feat in knee_rotation_features:
#     right_mean_after = feature_table.loc[feature_table["leg_col"] == 1, feat].mean()
#     left_mean_after = feature_table.loc[feature_table["leg_col"] == 0, feat].mean()
#     print(f"{feat}: right_mean_after={right_mean_after:.4f}, left_mean_after={left_mean_after:.4f}")

def get_column_index_for_trial(concept_name, leg_col):
    if concept_name in paired_angles:
        right_col, left_col = paired_angles[concept_name]
        col_name = right_col if leg_col == 1 else left_col
    else:
        col_name = single_angles[concept_name]
    return column_names.index(col_name)


def plot_fatigue_comparison(angle_name, records, feature_table):

    save_path = (
        f"{BASE}/figures/fatigue_comparison/"
        f"{angle_name}_fatigue_comparison.png"
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if os.path.exists(save_path):
        print(f"{angle_name}: already exists, skipping.")
        return

    non_fatigued_means = []
    fatigued_means = []

    # group records once
    records_by_participant = {}

    for r in records:
        records_by_participant.setdefault(
            r["participant_idx"], []
        ).append(r)

    subs = feature_table["sub"].unique()

    for sub in subs:

        p_idx = sub - 1

        sub_records = records_by_participant.get(
            p_idx, []
        )

        nf_curves = []
        f_curves = []

        for r in sub_records:

            col_idx = get_column_index_for_trial(
                angle_name,
                r["leg_col"]
            )

            curve = r["window"][:, col_idx]

            if r["fatigued"]:
                f_curves.append(curve)
            else:
                nf_curves.append(curve)

        if nf_curves:
            non_fatigued_means.append(
                np.mean(nf_curves, axis=0)
            )

        if f_curves:
            fatigued_means.append(
                np.mean(f_curves, axis=0)
            )

    if not non_fatigued_means or not fatigued_means:
        print(f"{angle_name}: insufficient data, skipping.")
        return

    nf_grand_mean = np.mean(
        non_fatigued_means, axis=0
    )

    f_grand_mean = np.mean(
        fatigued_means, axis=0
    )

    nf_std = np.std(
        non_fatigued_means, axis=0
    )

    f_std = np.std(
        fatigued_means, axis=0
    )

    time_axis = (
        np.arange(len(nf_grand_mean)) - window_before
    ) * dt

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        time_axis,
        nf_grand_mean,
        label="Non-fatigued",
        color="blue"
    )

    ax.fill_between(
        time_axis,
        nf_grand_mean - nf_std,
        nf_grand_mean + nf_std,
        alpha=0.2,
        color="blue"
    )

    ax.plot(
        time_axis,
        f_grand_mean,
        label="Fatigued",
        color="red"
    )

    ax.fill_between(
        time_axis,
        f_grand_mean - f_std,
        f_grand_mean + f_std,
        alpha=0.2,
        color="red"
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="Initial Contact"
    )

    ax.set_xlabel("Time relative to IC (s)")
    ax.set_ylabel(f"{angle_name} (degrees)")

    ax.set_title(
        f"{angle_name}: Fatigued vs Non-fatigued"
    )

    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {angle_name}")

import os
all_angle_concepts = list(paired_angles.keys()) + list(single_angles.keys())
print(all_angle_concepts)

figures_dir = f"{BASE}/figures/fatigue_comparison"
for angle_name in all_angle_concepts:
    save_path = f"{figures_dir}/{angle_name}_fatigue_comparison.png"
    if os.path.exists(save_path):
        print(f"{angle_name}: already exists, skipping.")
        continue
    print(f"Plotting {angle_name}...")
    plot_fatigue_comparison(angle_name, records, feature_table)

# feature_to_check = "knee_flexion_rom"

# participant_deltas = []

# for sub in feature_table["sub"].unique():
#     sub_data = feature_table[feature_table["sub"] == sub]

#     nf_mean = sub_data[sub_data["fatigued"] == False][feature_to_check].mean()
#     f_mean = sub_data[sub_data["fatigued"] == True][feature_to_check].mean()

#     if pd.notna(nf_mean) and pd.notna(f_mean):
#         participant_deltas.append({"sub": sub, "delta": f_mean - nf_mean})

# delta_df = pd.DataFrame(participant_deltas)
# print(delta_df.describe())

# fig, ax = plt.subplots()
# ax.hist(delta_df["delta"], bins=15, edgecolor="black")
# ax.axvline(0, color="red", linestyle="--", label="No change")
# ax.set_xlabel(f"Δ {feature_to_check} (fatigued − non-fatigued)")
# ax.set_ylabel("Number of participants")
# ax.set_title(f"Per-participant fatigue difference: {feature_to_check}")
# ax.legend()
# plt.savefig(f"{BASE}/figures/{feature_to_check}_delta_hist.png")
# plt.show()

# feature_to_check = "knee_flexion_ic"

# participant_deltas = []

# for sub in feature_table["sub"].unique():
#     sub_data = feature_table[feature_table["sub"] == sub]

#     nf_mean = sub_data[sub_data["fatigued"] == False][feature_to_check].mean()
#     f_mean = sub_data[sub_data["fatigued"] == True][feature_to_check].mean()

#     if pd.notna(nf_mean) and pd.notna(f_mean):
#         participant_deltas.append({"sub": sub, "delta": f_mean - nf_mean})

# delta_df = pd.DataFrame(participant_deltas)
# print(delta_df.describe())

# fig, ax = plt.subplots()
# ax.hist(delta_df["delta"], bins=15, edgecolor="black")
# ax.axvline(0, color="red", linestyle="--", label="No change")
# ax.set_xlabel(f"Δ {feature_to_check} (fatigued − non-fatigued)")
# ax.set_ylabel("Number of participants")
# ax.set_title(f"Per-participant fatigue difference: {feature_to_check}")
# ax.legend()
# plt.savefig(f"{BASE}/figures/{feature_to_check}_delta_hist.png")
# plt.show()

os.makedirs(f"{BASE}/figures/delta_histograms", exist_ok=True)
figures_delta_dir = f"{BASE}/figures/delta_histograms"
os.makedirs(figures_delta_dir, exist_ok=True)

def compute_participant_deltas(feature_name, feature_table):
    grouped = feature_table.groupby(
        ["sub", "fatigued"]
    )[feature_name].mean().unstack()
    if False not in grouped.columns or True not in grouped.columns:
        return np.array([])
    grouped = grouped.dropna(
        subset=[False, True]
    )
    deltas = (
        grouped[True] - grouped[False]
    ).to_numpy()
    return deltas

metadata_cols = [
    "participant_idx",
    "leg_col",
    "trial_idx",
    "file",
    "fatigued",
    "sub",
    "participant_id",
    "group"
]

feature_cols = [
    c for c in feature_table.columns
    if c not in metadata_cols
]
saved_count = 0

for feat in feature_cols:
    save_path = f"{figures_delta_dir}/{feat}_delta_hist.png"
    if os.path.exists(save_path):
        continue
    deltas = compute_participant_deltas(feat, feature_table)
    if len(deltas) == 0:
        continue
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(deltas, bins=15, edgecolor="black")
    ax.axvline(0, color="red", linestyle="--", label="No change")
    ax.set_xlabel(f"Δ {feat} (fatigued − non-fatigued)")
    ax.set_ylabel("Number of participants")
    ax.set_title(
        f"Per-participant fatigue difference: {feat}"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    saved_count += 1
print(f"Generated {saved_count} new histograms.")

from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

y = feature_table["fatigued"].astype(int).values
groups = feature_table["sub"].values
X = feature_table[feature_cols]

print(X.shape, y.shape, groups.shape)

#baseline 1: majority
outer_cv = GroupKFold(n_splits=5)

majority_scores = []

for train_idx, test_idx in outer_cv.split(X, y, groups):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    score = balanced_accuracy_score(y_test, preds)
    majority_scores.append(score)

print(f"Majority-class balanced accuracy: {np.mean(majority_scores):.3f} (+/- {np.std(majority_scores):.3f})")

#baseline 2: stratified
stratified_scores = []

for train_idx, test_idx in outer_cv.split(X, y, groups):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = DummyClassifier(strategy="stratified", random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    score = balanced_accuracy_score(y_test, preds)
    stratified_scores.append(score)

print(f"Stratified-random balanced accuracy: {np.mean(stratified_scores):.3f} (+/- {np.std(stratified_scores):.3f})")

meta_cols = ["sub", "participant_idx", "group", "condition", "fatigued", "leg_side", "SLH_id"]
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
scoring = {'balanced_accuracy': make_scorer(balanced_accuracy_score)}

# leaky cv
cv_naive = KFold(n_splits=5, shuffle=True, random_state=42)
results_naive = cross_validate(rf_model, X, y, cv=cv_naive, scoring=scoring)

# participant-grouped cv
cv_grouped = GroupKFold(n_splits=5)
results_grouped = cross_validate(rf_model, X, y, groups=groups, cv=cv_grouped, scoring=scoring)

mean_naive = results_naive['test_balanced_accuracy'].mean()
std_naive = results_naive['test_balanced_accuracy'].std()
mean_grouped = results_grouped['test_balanced_accuracy'].mean()
std_grouped = results_grouped['test_balanced_accuracy'].std()

print("Data Leakage Impact")
print(f"Naive (Leaky) KFold Balanced Accuracy: {mean_naive:.4f} ± {std_naive:.4f}")
print(f"Correct GroupKFold Balanced Accuracy:  {mean_grouped:.4f} ± {std_grouped:.4f}")
print(f"Leakage Inflation Delta:              +{(mean_naive - mean_grouped):.4f}")
print(SLH_metadata_right[SLH_metadata_right["sub"] == 5].to_string())

# original RF pipeline (NOT USING ANYMORE)

# outer_cv = GroupKFold(n_splits=5)
# inner_cv = GroupKFold(n_splits=4)

# pipe_rf = Pipeline([
#     ('scaler', StandardScaler()),
#     ('model', RandomForestClassifier(random_state=42))
# ])

# param_grid_rf = {
#     'model__n_estimators': [50, 100, 200],
#     'model__max_depth': [None, 4, 5],
#     'model__max_features': ['sqrt', 'log2']
# }

# def run_nested_cv(pipeline, param_grid, X, y, groups, outer_cv, inner_cv):
#     X = pd.DataFrame(X)
#     y = pd.Series(y)
#     groups = pd.Series(groups)
#     outer_scores = []

#     for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups)):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
#         groups_train = groups.iloc[train_idx]

#         clf = GridSearchCV(
#             estimator=pipeline,
#             param_grid=param_grid,
#             scoring=make_scorer(balanced_accuracy_score),
#             cv=inner_cv,
#             n_jobs=-1
#         )

#         clf.fit(X_train, y_train, groups=groups_train)
#         best_model = clf.best_estimator_

#         preds = best_model.predict(X_test)
#         score = balanced_accuracy_score(y_test, preds)
#         outer_scores.append(score)

#     return np.array(outer_scores)

# rf_nested_scores = run_nested_cv(
#     pipeline=pipe_rf,
#     param_grid=param_grid_rf,
#     X=X,
#     y=y,
#     groups=groups,
#     outer_cv=outer_cv,
#     inner_cv=inner_cv
# )

# print("Nested Grouped CV Results (Random Forest)")
# print(f"Outer Fold Balanced Accuracy Scores: {np.round(rf_nested_scores, 4)}")
# print(f"Mean Nested Balanced Accuracy:       {rf_nested_scores.mean():.4f} ± {rf_nested_scores.std():.4f}")

# claude check 11/16/2026

pr = column_names.index("pelvis_rotation")
rows = []
for r in records:
    v = r["window"][window_before, pr]
    if r["leg_col"] == 0:
        v = -v   # undo flip
    rows.append((r["participant_idx"] + 1, r["leg_col"], v))
pr_df = pd.DataFrame(rows, columns=["sub", "leg_col", "pelvis_rot_ic_orig"])
print(pr_df.groupby("leg_col")["pelvis_rot_ic_orig"].describe().round(1))

print("centered flag still present:", "knee_rotation_centered" in feature_table.columns)
kr = ["knee_rotation_ic", "knee_rotation_rom", "knee_rotation_std",
      "knee_rotation_maxvel", "knee_rotation_change", "knee_rotation_auc"]
print(feature_table.groupby("leg_col")[kr].agg(["mean", "std"]).round(3).T)

linear_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

param_grid_lr = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__penalty": ["l1", "l2"],
    "classifier__solver": ["liblinear"],
    "classifier__class_weight": [None, "balanced"]
}

outer_cv = GroupKFold(n_splits=5)
inner_cv = GroupKFold(n_splits=3)

def run_gscv(pipeline, param_grid, X, y, groups, outer_cv, inner_cv):
  X = pd.DataFrame(X)
  y = pd.DataFrame(y).values.ravel()
  groups = pd.Series(groups)
  outer_scores = []
  all_y_true = []
  all_y_pred = []
  all_y_prob = []
  fold_perm_importances = []

  for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups)):
    print(f"--- Starting Outer Fold {fold + 1} / {outer_cv.get_n_splits()} ---")
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups.iloc[train_idx]

    gscv = GridSearchCV(
      estimator=pipeline,
      param_grid = param_grid,
      cv=inner_cv,
      scoring='balanced_accuracy',
      n_jobs=-1,
      verbose=0
    )

    gscv.fit(X_train, y_train, groups=groups_train)
    best_model = gscv.best_estimator_

    perm_result = permutation_importance(
      best_model, X_test, y_test,
      scoring='balanced_accuracy',
      n_repeats=10,
      random_state=42,
      n_jobs=-1
    )
    fold_perm_importances.append(perm_result.importances_mean)

    y_pred = best_model.predict(X_test)
    if hasattr(best_model, "predict_proba"):
      y_prob = best_model.predict_proba(X_test)[:, 1]
    else:
      y_prob = best_model.decision_function(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)
    all_y_prob.extend(y_prob)

    score = gscv.score(X_test, y_test)
    outer_scores.append(score)

  return outer_scores, all_y_true, all_y_pred, all_y_prob, fold_perm_importances

def run_gscv_lr(pipeline, param_grid, X, y, groups, outer_cv, inner_cv):
  X = pd.DataFrame(X)
  y = pd.DataFrame(y).values.ravel()
  groups = pd.Series(groups)
  outer_scores = []
  all_y_true = []
  all_y_pred = []
  all_y_prob = []
  fold_coefficients = []

  for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups)):
    print(f"--- Starting Outer Fold {fold + 1} / {outer_cv.get_n_splits()} ---")
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups.iloc[train_idx]

    gscv = GridSearchCV(
      estimator=pipeline,
      param_grid = param_grid,
      cv=inner_cv,
      scoring='balanced_accuracy',
      n_jobs=-1,
      verbose=2
    )

    gscv.fit(X_train, y_train, groups=groups_train)
    best_model = gscv.best_estimator_

    fold_coef = best_model.named_steps['classifier'].coef_.ravel()
    fold_coefficients.append(fold_coef)

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)
    all_y_prob.extend(y_prob)

    score = gscv.score(X_test, y_test)
    outer_scores.append(score)

  return outer_scores, all_y_true, all_y_pred, all_y_prob, np.array(fold_coefficients)

scores_lr, all_y_true_lr, all_y_pred_lr, all_y_prob_lr, lr_coefs = run_gscv_lr(linear_pipeline, param_grid_lr, X, y, groups, outer_cv, inner_cv)
print("Nested Grouped CV Results (Logistic Regression)")
print("Outer fold scores (balanced accuracy):", scores_lr)
print("Mean balanced accuracy:", sum(scores_lr)/len(scores_lr))
print("Confusion Matrix:\n", confusion_matrix(all_y_true_lr, all_y_pred_lr))
print("\nClassification Report:\n", classification_report(all_y_true_lr, all_y_pred_lr))
roc_auc = roc_auc_score(all_y_true_lr, all_y_prob_lr)
print(f"Global ROC-AUC: {roc_auc:.4f}")

results_file_lr = f"{BASE}/data_processed/lr_results.pkl"
joblib.dump(
    (scores_lr, all_y_true_lr, all_y_pred_lr, all_y_prob_lr, lr_coefs),
    results_file_lr,
)
print(f"saved {results_file_lr}")

svm_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(random_state=42))
])

param_grid_svm = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__kernel": ["linear"],
    "classifier__class_weight": [None, "balanced"],
}

results_file_svm = f"{BASE}/data_processed/svm_results.pkl"

if os.path.exists(results_file_svm):
    print("Loading saved svm results...")
    scores_svm, all_y_true_svm, all_y_pred_svm, all_y_prob_svm, fold_perm_importances_svm = joblib.load(results_file_svm)
else:
    print("Running Random Forest grid search...")
    scores_svm, all_y_true_svm, all_y_pred_svm, all_y_prob_svm, fold_perm_importances_svm = run_gscv(
        svm_pipeline, param_grid_svm, X, y, groups, outer_cv, inner_cv
    )
    joblib.dump((scores_svm, all_y_true_svm, all_y_pred_svm, all_y_prob_svm, fold_perm_importances_svm), results_file_svm)
    print("Results saved successfully!")

# scores_svm, all_y_true_svm, all_y_pred_svm, all_y_prob_svm, fold_perm_importances_svm = run_gscv(svm_pipeline, param_grid_svm, X, y, groups, outer_cv, inner_cv)
print("Nested Grouped CV Results (SVM)")
print("Outer fold scores (balanced accuracy):", scores_svm)
print("Mean balanced accuracy:", sum(scores_svm)/len(scores_svm))
print("Confusion Matrix:\n", confusion_matrix(all_y_true_svm, all_y_pred_svm))
print("\nClassification Report:\n", classification_report(all_y_true_svm, all_y_pred_svm))
roc_auc = roc_auc_score(all_y_true_svm, all_y_prob_svm)
print(f"Global ROC-AUC: {roc_auc:.4f}")

forest_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

param_grid_rf = {
    "classifier__n_estimators": [200, 400],
    "classifier__max_depth": [None, 8],
    "classifier__min_samples_leaf": [2, 5],
    "classifier__max_features": ["sqrt"],
    "classifier__class_weight": [None, "balanced"]
}

# scores_rf, all_y_true_rf, all_y_pred_rf, all_y_prob_rf = run_gscv(forest_pipeline, param_grid_rf, X, y, groups, outer_cv, inner_cv)


results_file_rf = f"{BASE}/data_processed/rf_results.pkl"
if os.path.exists(results_file_rf):
    print("Loading saved RF results...")
    (scores_rf, all_y_true_rf, all_y_pred_rf, all_y_prob_rf, fold_perm_importances_rf) = joblib.load(results_file_rf)
else:
    print("Running Random Forest grid search...")
    (scores_rf, all_y_true_rf, all_y_pred_rf, all_y_prob_rf, fold_perm_importances_rf) = run_gscv(forest_pipeline, param_grid_rf, X, y, groups, outer_cv, inner_cv)
    joblib.dump((scores_rf, all_y_true_rf, all_y_pred_rf, all_y_prob_rf, fold_perm_importances_rf), results_file_rf)
    print("Results saved successfully!")


print("Nested Grouped CV Results (Random Forest)")
print("Outer fold scores (balanced accuracy):", scores_rf)
print("Mean balanced accuracy:", sum(scores_rf)/len(scores_rf))
print("Confusion Matrix:\n", confusion_matrix(all_y_true_rf, all_y_pred_rf))
print("\nClassification Report:\n", classification_report(all_y_true_rf, all_y_pred_rf))
roc_auc = roc_auc_score(all_y_true_rf, all_y_prob_rf)
print(f"Global ROC-AUC: {roc_auc:.4f}")

base_dir = Path(BASE) if "BASE" in globals() else Path(__file__).resolve().parent
tables_dir = base_dir / "data_processed" / "paper_tables"
tables_dir.mkdir(parents=True, exist_ok=True)
table2_path = tables_dir / "table2_leakage_comparison.csv"


def eval_split_strategy(estimator, X_data, y_data, splitter, groups=None):
  """Run out-of-fold evaluation for a given splitter (KFold or GroupKFold)."""
  X_df = pd.DataFrame(X_data).reset_index(drop=True)
  y_arr = np.asarray(y_data).ravel()
  g_arr = np.asarray(groups).ravel() if groups is not None else None

  oof_pred = np.zeros(len(y_arr), dtype=int)
  oof_prob = np.full(len(y_arr), np.nan, dtype=float)

  split_iter = (
      splitter.split(X_df, y_arr, g_arr)
      if isinstance(splitter, GroupKFold)
      else splitter.split(X_df, y_arr)
  )

  for tr_idx, te_idx in split_iter:
    model = clone(estimator)
    model.fit(X_df.iloc[tr_idx], y_arr[tr_idx])
    oof_pred[te_idx] = model.predict(X_df.iloc[te_idx])
    if hasattr(model, "predict_proba"):
      oof_prob[te_idx] = model.predict_proba(X_df.iloc[te_idx])[:, 1]
    elif hasattr(model, "decision_function"):
      oof_prob[te_idx] = model.decision_function(X_df.iloc[te_idx])

  bal_acc = float(balanced_accuracy_score(y_arr, oof_pred))
  roc_auc = (
      float(roc_auc_score(y_arr, oof_prob))
      if not np.isnan(oof_prob).any()
      else np.nan
  )
  return bal_acc, roc_auc

leakage_models = []
if "linear_pipeline" in globals():
  leakage_models.append(("Logistic Regression", linear_pipeline))
if "svm_pipeline" in globals():
  leakage_models.append((
      "Linear SVM",
      Pipeline([
          ("imputer", SimpleImputer(strategy="median")),
          ("scaler", StandardScaler()),
          ("classifier", SVC(C=1.0, kernel="linear", probability=True, random_state=42)),
      ]),
  ))
if "forest_pipeline" in globals():
  leakage_models.append(("Random Forest", forest_pipeline))

if not leakage_models:
  leakage_models.append((
      "Logistic Regression",
      Pipeline([
          ("imputer", SimpleImputer(strategy="median")),
          ("scaler", StandardScaler()),
          ("classifier", LogisticRegression(max_iter=5000, random_state=42)),
      ]),
  ))

trial_cv = KFold(n_splits=5, shuffle=True, random_state=42)
grouped_cv = GroupKFold(n_splits=5)

leakage_rows = []
for model_name, est in leakage_models:
  trial_ba, trial_auc = eval_split_strategy(est, X, y, trial_cv, groups=None)
  grp_ba, grp_auc = eval_split_strategy(est, X, y, grouped_cv, groups=groups)

  leakage_rows.append({
      "Model": model_name,
      "Trial_Split_Bal_Acc": round(trial_ba, 4),
      "Grouped_Split_Bal_Acc": round(grp_ba, 4),
      "Bal_Acc_Inflation": round(trial_ba - grp_ba, 4),
      "Trial_Split_ROC_AUC": round(trial_auc, 4) if pd.notna(trial_auc) else np.nan,
      "Grouped_Split_ROC_AUC": round(grp_auc, 4) if pd.notna(grp_auc) else np.nan,
      "ROC_AUC_Inflation": (
          round(trial_auc - grp_auc, 4)
          if (pd.notna(trial_auc) and pd.notna(grp_auc))
          else np.nan
      ),
  })

table2_df = pd.DataFrame(leakage_rows)
table2_df.to_csv(table2_path, index=False)
print(f"\nSaved {table2_path}:")
print(table2_df.to_string(index=False))

# --- Step 4: Participant Demographics & Trial Count Summary Table ---
log_candidates = [
    base_dir / "data_raw" / "participant_log.xlsx",
    base_dir / "data_raw" / "participants" / "participant_log.xlsx",
]
log_path = next((p for p in log_candidates if p.exists()), None)
slh_path = base_dir / "data_processed" / "slh_features.csv"

if log_path is None or not slh_path.exists():
  raise FileNotFoundError(
      f"Missing required files: log_path={log_path}, slh_path={slh_path}"
  )

raw_log = pd.read_excel(log_path)
plog = raw_log.iloc[1:].copy()
plog.columns = [
    str(val).strip() if pd.notna(val) else "" for val in raw_log.iloc[0]
]

valid_cols = [
    str(c).strip()
    for c in plog.columns
    if pd.notna(c)
    and str(c).strip() != ""
    and str(c).strip().lower() != "nan"
    and not str(c).strip().startswith("Unnamed")
]
plog = plog[valid_cols].dropna(how="all").reset_index(drop=True)

plog = plog.rename(
    columns={
        "participants": "participant_id",
        "group (ACLG=1 ; CG=2)": "group",
        "Gender (female=1; male=2)": "gender",
        "Jumping height pre fatigue (cm)": "jump_ht_pre_cm",
        "Jumping height post fatigue (cm)": "jump_ht_post_cm",
        "BORG CR10 pre fatigue": "borg_pre",
        "BORG CR10 post fatigue": "borg_post",
    }
)
plog["participant_id"] = plog["participant_id"].astype(str).str.strip()

for col in [
    "group",
    "gender",
    "Age",
    "Height (m)",
    "Weight (kg)",
    "BMI",
    "jump_ht_pre_cm",
    "jump_ht_post_cm",
    "borg_pre",
    "borg_post",
]:
  if col in plog.columns:
    plog[col] = pd.to_numeric(plog[col], errors="coerce")

slh_df = pd.read_csv(slh_path)
slh_df["participant_id"] = slh_df["participant_id"].astype(str).str.strip()
active_pids = set(slh_df["participant_id"].unique())
plog_43 = plog[plog["participant_id"].isin(active_pids)].copy()

trial_counts = (
    slh_df.groupby("participant_id")
    .agg(
        n_trials=("fatigued", "count"),
        n_fatigued=(
            "fatigued",
            lambda s: int(pd.Series(s).astype(bool).sum()),
        ),
        n_nonfatigued=(
            "fatigued",
            lambda s: int((~pd.Series(s).astype(bool)).sum()),
        ),
    )
    .reset_index()
)
merged_demo = plog_43.merge(trial_counts, on="participant_id", how="left")

demo_rows = []
cohort_slices = [("Overall (N=43)", merged_demo)] + [
    (
        "ACL Group (group=1)" if g == 1 else "Control Group (group=2)",
        merged_demo[merged_demo["group"] == g],
    )
    for g in sorted(merged_demo["group"].dropna().unique())
]

for label, sub in cohort_slices:
  n_m = int((sub["gender"] == 2).sum())
  n_f = int((sub["gender"] == 1).sum())
  demo_rows.append({
      "Cohort": label,
      "Participants": len(sub),
      "Male / Female": f"{n_m} / {n_f}",
      "Age (yrs)": f"{sub['Age'].mean():.1f} ± {sub['Age'].std(ddof=1):.1f}",
      "Height (m)": (
          f"{sub['Height (m)'].mean():.2f} ± {sub['Height (m)'].std(ddof=1):.2f}"
      ),
      "Weight (kg)": (
          f"{sub['Weight (kg)'].mean():.1f} ±"
          f" {sub['Weight (kg)'].std(ddof=1):.1f}"
      ),
      "BMI": f"{sub['BMI'].mean():.1f} ± {sub['BMI'].std(ddof=1):.1f}",
      "Total Trials": int(sub["n_trials"].sum()),
      "Fatigued / Non-Fatigued": (
          f"{int(sub['n_fatigued'].sum())} / {int(sub['n_nonfatigued'].sum())}"
      ),
      "Jump Ht Pre→Post (cm)": (
          f"{sub['jump_ht_pre_cm'].mean():.1f} →"
          f" {sub['jump_ht_post_cm'].mean():.1f}"
      ),
      "BORG Pre→Post": (
          f"{sub['borg_pre'].mean():.1f} → {sub['borg_post'].mean():.1f}"
      ),
  })

summary_table_path = tables_dir / "table_participant_summary.csv"
pd.DataFrame(demo_rows).to_csv(summary_table_path, index=False)
print(f"\nsaved {summary_table_path}:")
print(pd.DataFrame(demo_rows).to_string(index=False))

figures_dir = base_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

gen_fig_script = base_dir / "generate_figures.py"
if gen_fig_script.exists():
  print(f"\nRunning {gen_fig_script}...")
  subprocess.run([sys.executable, str(gen_fig_script)], check=True)
else:
  print(f"\nNote: {gen_fig_script} not found; skipping external figure script.")

png_files = sorted(figures_dir.glob("*.png"))
print(f"Found {len(png_files)} PNG file(s) in {figures_dir}:")
for p in png_files:
  print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

if "merged_demo" in globals() and {
    "group",
    "jump_ht_pre_cm",
    "jump_ht_post_cm",
}.issubset(merged_demo.columns):
  grp_means = (
      merged_demo.groupby("group")[["jump_ht_pre_cm", "jump_ht_post_cm"]]
      .mean()
      .rename(index={1: "ACL Group (1)", 2: "Control Group (2)"})
  )
  x = np.arange(len(grp_means))
  w = 0.35
  axes[0].bar(
      x - w / 2,
      grp_means["jump_ht_pre_cm"],
      width=w,
      label="Pre-Fatigue",
  )
  axes[0].bar(
      x + w / 2,
      grp_means["jump_ht_post_cm"],
      width=w,
      label="Post-Fatigue",
  )
  axes[0].set_xticks(x)
  axes[0].set_xticklabels(grp_means.index)
  axes[0].set_ylabel("Jump Height (cm)")
  axes[0].set_title("Jump Height Pre vs. Post Fatigue")
  axes[0].legend(frameon=False)

mixed_candidates = sorted(tables_dir.glob("*mixed*.csv"))
if mixed_candidates:
  mdf = pd.read_csv(mixed_candidates[0])
  coef_col = next(
      (c for c in ["coef", "Estimate", "beta", "effect"] if c in mdf.columns),
      None,
  )
  term_col = next(
      (
          c
          for c in ["feature", "term", "variable", "predictor"]
          if c in mdf.columns
      ),
      None,
  )
  if coef_col and term_col:
    top_m = (
        mdf.assign(abs_coef=mdf[coef_col].abs())
        .sort_values("abs_coef", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    axes[1].barh(top_m[term_col].astype(str), top_m[coef_col])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel(f"Effect ({coef_col})")
    axes[1].set_title("Top 10 Mixed-Effects Terms")
  else:
    axes[1].text(
        0.5,
        0.5,
        "Mixed-effects columns not matched",
        ha="center",
        va="center",
    )
    axes[1].set_axis_off()
else:
  axes[1].text(
      0.5, 0.5, "No *mixed*.csv found in paper_tables/", ha="center", va="center"
  )
  axes[1].set_axis_off()

plt.tight_layout()
summary_fig_path = figures_dir / "fig_fatigue_and_mixed_effects_summary.png"
plt.savefig(summary_fig_path, dpi=300)
plt.close(fig)
print(f"Saved {summary_fig_path}")

csv_files = sorted(tables_dir.glob("*.csv"))
print(f"\nAuditing {len(csv_files)} CSV table(s) in {tables_dir}:")
for csv_p in csv_files:
  tdf = pd.read_csv(csv_p)
  na_count = int(tdf.isna().sum().sum())
  float_cols = tdf.select_dtypes(include=["float", "float64"]).columns.tolist()
  print(f"\n--- {csv_p.name} (rows={len(tdf)}, cols={len(tdf.columns)}, NaNs={na_count}) ---")
  if float_cols:
    for fc in float_cols:
      vals = tdf[fc].dropna()
      max_dec = max(
          (
              len(f"{v:.10f}".rstrip("0").split(".")[1])
              if "." in f"{v:.10f}".rstrip("0")
              else 0
          )
          for v in vals
      )
      print(f"  float col '{fc}': max decimals={max_dec}")
  print(tdf.head(5).to_string(index=False))
raise SystemExit

# groups_oof = []
# for train_idx, test_idx in outer_cv.split(X, y, groups):
#     groups_oof.extend(groups[test_idx])

# trial_results = {
#     'participant_id': groups_oof,
#     'y_pred': all_y_pred_rf,
#     'y_true': all_y_true_rf
# }
# trial_results_df = pd.DataFrame(trial_results)
# unique_participants = trial_results_df['participant_id'].unique()
# boot_scores = []

# for i in range(1000):
#   picked_ids = np.random.choice(unique_participants, size=len(unique_participants), replace=True)
#   sampled_dfs = []
#   for pid in picked_ids:
#     trial_rows = trial_results_df[trial_results_df['participant_id']==pid]
#     sampled_dfs.append(trial_rows)

#   boot_sample = pd.concat(sampled_dfs, ignore_index=True)
#   score = balanced_accuracy_score(boot_sample['y_true'], boot_sample['y_pred'])
#   boot_scores.append(score)

# ci_lower = np.percentile(boot_scores, 2.5)
# ci_upper = np.percentile(boot_scores, 97.5)
# mean_boot = np.mean(boot_scores)
# print(f"Random Forest Balanced accuracy = {mean_boot:.2f} (95% participant-bootstrap CI: {ci_lower:.2f}–{ci_upper:.2f})")

# trial_results = {
#     'participant_id': groups_oof,
#     'y_pred': all_y_pred_svm,
#     'y_true': all_y_true_svm
# }
# trial_results_df = pd.DataFrame(trial_results)
# unique_participants = trial_results_df['participant_id'].unique()
# boot_scores = []

# for i in range(1000):
#   picked_ids = np.random.choice(unique_participants, size=len(unique_participants), replace=True)
#   sampled_dfs = []
#   for pid in picked_ids:
#     trial_rows = trial_results_df[trial_results_df['participant_id']==pid]
#     sampled_dfs.append(trial_rows)

#   boot_sample = pd.concat(sampled_dfs, ignore_index=True)
#   score = balanced_accuracy_score(boot_sample['y_true'], boot_sample['y_pred'])
#   boot_scores.append(score)

# ci_lower = np.percentile(boot_scores, 2.5)
# ci_upper = np.percentile(boot_scores, 97.5)
# mean_boot = np.mean(boot_scores)
# print(f"SVM Balanced accuracy = {mean_boot:.2f} (95% participant-bootstrap CI: {ci_lower:.2f}–{ci_upper:.2f})")

# trial_results = {
#     'participant_id': groups_oof,
#     'y_pred': all_y_pred_lr,
#     'y_true': all_y_true_lr
# }
# trial_results_df = pd.DataFrame(trial_results)
# unique_participants = trial_results_df['participant_id'].unique()
# boot_scores = []

# for i in range(1000):
#   picked_ids = np.random.choice(unique_participants, size=len(unique_participants), replace=True)
#   sampled_dfs = []
#   for pid in picked_ids:
#     trial_rows = trial_results_df[trial_results_df['participant_id']==pid]
#     sampled_dfs.append(trial_rows)

#   boot_sample = pd.concat(sampled_dfs, ignore_index=True)
#   score = balanced_accuracy_score(boot_sample['y_true'], boot_sample['y_pred'])
#   boot_scores.append(score)

# ci_lower = np.percentile(boot_scores, 2.5)
# ci_upper = np.percentile(boot_scores, 97.5)
# mean_boot = np.mean(boot_scores)
# print(f"Logistic Regression Balanced accuracy = {mean_boot:.2f} (95% participant-bootstrap CI: {ci_lower:.2f}–{ci_upper:.2f})")

#participant level bootstrap (chatgpt check 11/25/26)
groups_oof = []
for train_idx, test_idx in outer_cv.split(X, y, groups):
    groups_oof.extend(groups[test_idx])
groups_oof = np.asarray(groups_oof)

def participant_bootstrap(
    y_true,
    y_pred,
    participant_ids,
    n_bootstrap=1000,
    random_state=42
):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    participant_ids = np.asarray(participant_ids)
    unique_ids = np.unique(participant_ids)
    participant_indices = {
        pid: np.where(participant_ids == pid)[0]
        for pid in unique_ids
    }
    rng = np.random.default_rng(random_state)
    boot_scores = []
    for _ in range(n_bootstrap):
        sampled_ids = rng.choice(
            unique_ids,
            size=len(unique_ids),
            replace=True
        )
        sampled_indices = np.concatenate([
            participant_indices[pid]
            for pid in sampled_ids
        ])
        score = balanced_accuracy_score(
            y_true[sampled_indices],
            y_pred[sampled_indices]
        )
        boot_scores.append(score)
    boot_scores = np.asarray(boot_scores)

    ci_lower = np.percentile(boot_scores, 2.5)
    ci_upper = np.percentile(boot_scores, 97.5)

    return {
        "mean": boot_scores.mean(),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "scores": boot_scores
    }

rf_boot = participant_bootstrap(
    all_y_true_rf,
    all_y_pred_rf,
    groups_oof
)
print(
    f"Random Forest Balanced Accuracy = "
    f"{rf_boot['mean']:.3f} "
    f"(95% participant-bootstrap CI: "
    f"{rf_boot['ci_lower']:.3f}–{rf_boot['ci_upper']:.3f})"
)

svm_boot = participant_bootstrap(
    all_y_true_svm,
    all_y_pred_svm,
    groups_oof
)
print(
    f"SVM Balanced Accuracy = "
    f"{svm_boot['mean']:.3f} "
    f"(95% participant-bootstrap CI: "
    f"{svm_boot['ci_lower']:.3f}–{svm_boot['ci_upper']:.3f})"
)

lr_boot = participant_bootstrap(
    all_y_true_lr,
    all_y_pred_lr,
    groups_oof
)
print(
    f"Logistic Regression Balanced Accuracy = "
    f"{lr_boot['mean']:.3f} "
    f"(95% participant-bootstrap CI: "
    f"{lr_boot['ci_lower']:.3f}–{lr_boot['ci_upper']:.3f})"
)

coef_summary_df = pd.DataFrame({
    'feature': feature_cols,
    'mean_coef': np.mean(lr_coefs, axis=0),
    'std_coef': np.std(lr_coefs, axis=0),
    'pct_positive': (lr_coefs > 0).mean(axis=0) * 100
})

coef_summary_df['abs_mean_coef'] = coef_summary_df['mean_coef'].abs()
coef_summary_df = coef_summary_df.sort_values(by='abs_mean_coef', ascending=False)

print(coef_summary_df.head(10))

mean_perm_importances = np.mean(fold_perm_importances_svm, axis=0)
perm_sorted_idx = mean_perm_importances.argsort()[::-1]

perm_df = pd.DataFrame({
    'feature': feature_cols,
    'importance_mean': mean_perm_importances[perm_sorted_idx],
    'importance_std': np.std(fold_perm_importances_svm, axis=0)[perm_sorted_idx]
})

print(perm_df.head(10))
perm_df.to_csv("permutation_importance_results.csv", index=False)

mean_perm_importances_rf = np.mean(fold_perm_importances_rf, axis=0)
perm_sorted_idx_rf = mean_perm_importances_rf.argsort()[::-1]

perm_rf_df = pd.DataFrame({
    'feature': feature_cols,
    'importance_mean': mean_perm_importances_rf[perm_sorted_idx_rf],
    'importance_std': np.std(fold_perm_importances_rf, axis=0)[perm_sorted_idx_rf]
})

lr_top = coef_summary_df[['feature', 'mean_coef']].head(10).reset_index(drop=True)
lr_top.columns = ['Feature (LR)', 'Coef (LR)']

rf_top = perm_rf_df[['feature', 'importance_mean']].head(10).reset_index(drop=True)
rf_top.columns = ['Feature (RF)', 'Importance (RF)']

svm_top = perm_df[['feature', 'importance_mean']].head(10).reset_index(drop=True)
svm_top.columns = ['Feature (SVM)', 'Importance (SVM)']

comparison_table = pd.concat([lr_top, rf_top, svm_top], axis=1)
print("model feature comparison")
print(comparison_table)
comparison_table.to_csv(f"{BASE}/data_processed/model_feature_comparison.csv", index=False)

feature_groups = {
    "Knee only": [c for c in feature_cols if c.startswith("knee")],
    "Hip only": [c for c in feature_cols if c.startswith("hip")],
    "Knee + hip": [c for c in feature_cols if c.startswith("knee") or c.startswith("hip")],
    "Lower body": [c for c in feature_cols if c.startswith("knee") or c.startswith("hip") or c.startswith("ankle")],
    "Trunk and pelvis only": [c for c in feature_cols if c.startswith("trunk") or c.startswith("pelvis")],
    "Whole body": feature_cols
}

model_configs = {
    "Logistic Regression": (linear_pipeline, param_grid_lr),
    "SVM": (svm_pipeline, param_grid_svm),
    "Random Forest": (forest_pipeline, param_grid_rf)
}

ablation_cache_file = f"{BASE}/data_processed/ablation_cache.pkl"
if os.path.exists(ablation_cache_file):
    print("Loading saved ablation results...")
    ablation_cache = joblib.load(ablation_cache_file)
else:
    ablation_cache = {}

all_ablation_results = []
for model_name, (pipeline, param_grid) in model_configs.items():
    print(f"currently running {model_name}")

    for group_name, group_feats in feature_groups.items():
        if not group_feats:
            continue

        cache_key = (model_name, group_name)
        if cache_key in ablation_cache:
            print(f"  cached: {model_name} / {group_name}")
            all_ablation_results.append(ablation_cache[cache_key])
            continue

        X_subset = X[group_feats]

        scores, y_true, y_pred, y_prob, _ = run_gscv(
            pipeline, param_grid, X_subset, y, groups, outer_cv, inner_cv
        )

        bal_acc = balanced_accuracy_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_prob)

        result = {
            "Model": model_name,
            "Feature group": group_name,
            "Balanced accuracy": round(bal_acc, 4),
            "ROC-AUC": round(roc_auc, 4)
        }
        all_ablation_results.append(result)

        ablation_cache[cache_key] = result
        joblib.dump(ablation_cache, ablation_cache_file)

master_ablation_df = pd.DataFrame(all_ablation_results)
print(master_ablation_df)
master_ablation_df.to_csv(f"{BASE}/data_processed/master_feature_group_ablation.csv", index=False)