#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare BRCA survival labels + TITAN-style 5-fold site-preserved splits from TCGA-CDR SupplementalTableS1.xlsx.

Outputs (under out_dir):
  - BRCA_DSS_labels.csv / .xlsx      (patient_id, site, event, time, type)
  - BRCA_DSS_labels_5fold.csv/.xlsx  (+ fold)
  - BRCA_DSS_split_summary.txt       (counts per fold, sites per fold, events)

TITAN-style split:
  - group = site/TSS code (2nd token of TCGA barcode)
  - 5-fold CV, site-preserved (no site leakage across folds)
  - if sklearn supports StratifiedGroupKFold, we stratify by event to balance censoring ratio
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGKF = True
except Exception:
    HAS_SGKF = False


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def read_cdr_xlsx(xlsx_path: str) -> pd.DataFrame:
    # TCGA-CDR often has sheet name "TCGA-CDR"; fallback to first sheet.
    try:
        return pd.read_excel(xlsx_path, sheet_name="TCGA-CDR", engine="openpyxl")
    except Exception:
        return pd.read_excel(xlsx_path, sheet_name=0, engine="openpyxl")


def coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace(["#N/A", "NA", "N/A", ""], np.nan), errors="coerce")


def site_from_patient(patient_id: str) -> str:
    # patient_id: "TCGA-3C-AALI" -> site/TSS = "3C"
    parts = str(patient_id).split("-")
    return parts[1] if len(parts) >= 2 else "UNK"


def make_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    groups = df["site"].to_numpy()
    fold = np.full(len(df), -1, dtype=int)

    if HAS_SGKF:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        y = df["event"].to_numpy().astype(int)
        for k, (_, te) in enumerate(splitter.split(df, y, groups)):
            fold[te] = k
    else:
        # fallback: no stratification, but still site-preserved
        splitter = GroupKFold(n_splits=n_splits)
        for k, (_, te) in enumerate(splitter.split(df, groups=groups)):
            fold[te] = k

    assert (fold >= 0).all()
    return fold


def summarize_split(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Total patients: {len(df)}")
    lines.append(f"Total events:   {int(df['event'].sum())}")
    lines.append("")
    for k in sorted(df["fold"].unique()):
        sub = df[df["fold"] == k]
        lines.append(f"Fold {k}: n={len(sub)}, events={int(sub['event'].sum())}, sites={sub['site'].nunique()}")
        # 列一下该 fold 的 site code，方便你肉眼检查（不长的话）
        sites = sorted(sub["site"].unique().tolist())
        lines.append("  Sites: " + ", ".join(sites))
    lines.append("")
    # 检查 site 是否泄漏：每个 site 是否只出现在一个 fold
    site2fold = df.groupby("site")["fold"].nunique()
    bad = site2fold[site2fold > 1]
    if len(bad) == 0:
        lines.append("[OK] Site-preserved: no site appears in multiple folds.")
    else:
        lines.append("[WARN] Site leakage detected for these sites:")
        for s, n in bad.items():
            lines.append(f"  {s}: appears in {n} folds")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdr_xlsx", type=str, required=True,
                    help="TCGA-CDR-SupplementalTableS1.xlsx path")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="Output dir, e.g. /public_bme2/.../save/BRCA/survival")
    ap.add_argument("--cohort", type=str, default="BRCA",
                    help="Cancer type in column 'type', default BRCA")
    ap.add_argument("--endpoint", type=str, default="DSS",
                    choices=["DSS", "OS", "PFI", "DFI", "PFS"],
                    help="Which endpoint to prepare. TITAN survival uses DSS.")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export_xlsx", action="store_true",
                    help="Also export .xlsx in addition to .csv")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    df = read_cdr_xlsx(args.cdr_xlsx)
    df.columns = [str(c).strip() for c in df.columns]

    # Required columns
    pid_col = "bcr_patient_barcode"
    type_col = "type"
    event_col = args.endpoint
    time_col = f"{args.endpoint}.time"

    for c in [pid_col, type_col, event_col, time_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}'. Available head: {list(df.columns)[:50]}")

    lab = df[[pid_col, type_col, event_col, time_col]].copy()
    lab.columns = ["patient_id", "type", "event", "time"]
    lab["patient_id"] = lab["patient_id"].astype(str).str.strip().str.slice(0, 12)  # TCGA-XX-YYYY
    lab["type"] = lab["type"].astype(str).str.upper()

    lab["event"] = coerce_numeric(lab["event"])
    lab["time"] = coerce_numeric(lab["time"])

    # Filter cohort + validity
    lab = lab[lab["type"] == args.cohort.upper()].copy()
    lab = lab.dropna(subset=["patient_id", "event", "time"])
    lab = lab[lab["time"] > 0].copy()
    lab["event"] = lab["event"].astype(int)

    # De-duplicate by patient just in case (keep the row with max time)
    lab = lab.sort_values(["patient_id", "time"], ascending=[True, False]).drop_duplicates("patient_id")

    lab["site"] = lab["patient_id"].apply(site_from_patient)

    # Save basic label file
    base_name = f"{args.cohort.upper()}_{args.endpoint.upper()}"
    csv1 = out_dir / f"{base_name}_labels.csv"
    lab[["patient_id", "site", "event", "time", "type"]].to_csv(csv1, index=False)

    if args.export_xlsx:
        xlsx1 = out_dir / f"{base_name}_labels.xlsx"
        lab[["patient_id", "site", "event", "time", "type"]].to_excel(xlsx1, index=False)

    # Make folds
    lab = lab.reset_index(drop=True)
    folds = make_folds(lab, n_splits=args.n_splits, seed=args.seed)
    lab["fold"] = folds

    csv2 = out_dir / f"{base_name}_labels_{args.n_splits}fold.csv"
    lab[["patient_id", "site", "event", "time", "type", "fold"]].to_csv(csv2, index=False)

    if args.export_xlsx:
        xlsx2 = out_dir / f"{base_name}_labels_{args.n_splits}fold.xlsx"
        lab[["patient_id", "site", "event", "time", "type", "fold"]].to_excel(xlsx2, index=False)

    # Summary
    summary = summarize_split(lab)
    (out_dir / f"{base_name}_split_summary.txt").write_text(summary, encoding="utf-8")

    print("===================================")
    print("[DONE] Prepared labels + folds")
    print("Label CSV:", csv1)
    print("Fold CSV: ", csv2)
    print("Summary:  ", out_dir / f"{base_name}_split_summary.txt")
    print("StratifiedGroupKFold:", HAS_SGKF)
    print("===================================")


if __name__ == "__main__":
    main()
