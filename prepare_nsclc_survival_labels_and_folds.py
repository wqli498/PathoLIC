#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
    try:
        return pd.read_excel(xlsx_path, sheet_name="TCGA-CDR", engine="openpyxl")
    except Exception:
        return pd.read_excel(xlsx_path, sheet_name=0, engine="openpyxl")

def coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace(["#N/A", "NA", "N/A", ""], np.nan), errors="coerce")

def site_from_patient(patient_id: str) -> str:
    parts = str(patient_id).split("-")
    return parts[1] if len(parts) >= 2 else "UNK"

def make_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    groups = df["site"].to_numpy()
    fold = np.full(len(df), -1, dtype=int)
    if HAS_SGKF:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        y = df["event"].to_numpy().astype(int)
        for k, (_, te) in enumerate(splitter.split(df, y, groups)):
            fold[te] = k
    else:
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
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdr_xlsx", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--endpoint", type=str, default="DSS",
                    choices=["DSS","OS","PFI","DFI","PFS"])
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export_xlsx", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    df = read_cdr_xlsx(args.cdr_xlsx)
    df.columns = [str(c).strip() for c in df.columns]

    pid_col = "bcr_patient_barcode"
    type_col = "type"
    event_col = args.endpoint
    time_col = f"{args.endpoint}.time"
    for c in [pid_col, type_col, event_col, time_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}'")

    lab = df[[pid_col, type_col, event_col, time_col]].copy()
    lab.columns = ["patient_id", "type", "event", "time"]
    lab["patient_id"] = lab["patient_id"].astype(str).str.strip().str.slice(0, 12)
    lab["type"] = lab["type"].astype(str).str.upper()
    lab["event"] = coerce_numeric(lab["event"])
    lab["time"] = coerce_numeric(lab["time"])

    # ✅ NSCLC = LUAD + LUSC
    lab = lab[lab["type"].isin(["LUAD","LUSC"])].copy()
    lab = lab.dropna(subset=["patient_id","event","time"])
    lab = lab[lab["time"] > 0].copy()
    lab["event"] = lab["event"].astype(int)

    # 去重 patient（保留 time 最大的记录）
    lab = lab.sort_values(["patient_id","time"], ascending=[True, False]).drop_duplicates("patient_id")
    lab["site"] = lab["patient_id"].apply(site_from_patient)

    base = f"NSCLC_{args.endpoint.upper()}"
    csv1 = out_dir / f"{base}_labels.csv"
    lab[["patient_id","site","event","time","type"]].to_csv(csv1, index=False)

    if args.export_xlsx:
        lab[["patient_id","site","event","time","type"]].to_excel(out_dir / f"{base}_labels.xlsx", index=False)

    lab = lab.reset_index(drop=True)
    lab["fold"] = make_folds(lab, n_splits=args.n_splits, seed=args.seed)

    csv2 = out_dir / f"{base}_labels_{args.n_splits}fold.csv"
    lab[["patient_id","site","event","time","type","fold"]].to_csv(csv2, index=False)
    if args.export_xlsx:
        lab[["patient_id","site","event","time","type","fold"]].to_excel(out_dir / f"{base}_labels_{args.n_splits}fold.xlsx", index=False)

    (out_dir / f"{base}_split_summary.txt").write_text(summarize_split(lab), encoding="utf-8")

    print("[DONE]", csv1, csv2, "StratifiedGroupKFold:", HAS_SGKF)

if __name__ == "__main__":
    main()
