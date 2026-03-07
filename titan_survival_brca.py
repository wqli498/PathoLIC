#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TITAN-style survival prediction from precomputed slide embeddings (.pt).

Supports two protocols:
(A) Standard TITAN: 5-fold site-preserved CV over ALL patients (folds from labels_5fold_csv)
(B) Hold-out test (your train/val/test split):
    - Use train+val to select alpha by site-preserved CV (internal folds)
    - Train on train+val with best alpha
    - Evaluate once on holdout test

Key steps:
  1) slide .pt -> patient_id (first 12 chars) -> patient embedding (mean over slides)
  2) merge with DSS labels (patient_id, time, event)
  3) CoxPHSurvivalAnalysis with alpha grid (logspace 1..5, 25 points)
  4) metric: C-index (concordance_index_censored)

Dependencies:
  pandas numpy torch scikit-survival scikit-learn openpyxl
"""

import os
import glob
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

from sklearn.model_selection import GroupKFold
try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGKF = True
except Exception:
    HAS_SGKF = False


# -------------------------
# helpers
# -------------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def patient_from_slide_id(slide_id: str) -> str:
    return slide_id[:12]  # TCGA-XX-YYYY

def sample_type_from_slide_id(slide_id: str):
    # TCGA-3C-AALI-01Z-... -> "01"
    parts = slide_id.split("-")
    if len(parts) >= 4 and len(parts[3]) >= 2:
        return parts[3][:2]
    return None

def infer_source_split_from_path(pt_path: str) -> str:
    p = pt_path.replace("\\", "/")
    if "/train/" in p:
        return "train"
    if "/val/" in p:
        return "val"
    if "/test/" in p:
        return "test"
    return "unknown"

def load_one_pt(pt_path: str) -> np.ndarray:
    obj = torch.load(pt_path, map_location="cpu")
    if isinstance(obj, dict):
        for k in ["slide_emb", "emb", "embedding", "feat", "features"]:
            if k in obj:
                obj = obj[k]
                break
    t = obj if isinstance(obj, torch.Tensor) else torch.as_tensor(obj)
    t = t.detach().cpu().float().squeeze()
    if t.ndim != 1:
        t = t.reshape(-1)
    return t.numpy().astype(np.float32)

def l2_norm_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (n + eps)

def to_structured_y(event: np.ndarray, time: np.ndarray):
    return np.array(list(zip(event.astype(bool), time.astype(float))),
                    dtype=[("event", "?"), ("time", "<f8")])

def cindex(y_test, risk):
    return float(concordance_index_censored(y_test["event"], y_test["time"], risk)[0])

def collect_pt_files(dirs, recursive=True):
    files = []
    for d in dirs:
        pat = os.path.join(d, "**", "*.pt") if recursive else os.path.join(d, "*.pt")
        files.extend(glob.glob(pat, recursive=recursive))
    return sorted(set(files))


# -------------------------
# build patient embeddings
# -------------------------
def build_patient_embeddings(pt_files, tumor_only=True):
    rows = []
    dims = []

    for p in pt_files:
        slide_id = Path(p).stem
        if tumor_only:
            st = sample_type_from_slide_id(slide_id)
            if st is not None and st != "01":
                continue

        pid = patient_from_slide_id(slide_id)
        try:
            emb = load_one_pt(p)
        except Exception as e:
            print(f"[WARN] failed to load {p}: {e}")
            continue

        dims.append(int(emb.shape[0]))
        rows.append({
            "slide_id": slide_id,
            "patient_id": pid,
            "pt_path": p,
            "source_split": infer_source_split_from_path(p),
            "emb": emb
        })

    if len(rows) == 0:
        raise RuntimeError("No valid slide embeddings loaded. Check pt dirs / tumor_only / naming.")

    # keep most common dim
    dim_counts = {}
    for d in dims:
        dim_counts[d] = dim_counts.get(d, 0) + 1
    common_dim = max(dim_counts, key=lambda k: dim_counts[k])
    if len(dim_counts) > 1:
        print(f"[WARN] multiple embedding dims found: {dim_counts}. Keeping dim={common_dim}.")
        rows = [r for r in rows if r["emb"].shape[0] == common_dim]

    slide_df = pd.DataFrame([{k: r[k] for k in ["slide_id","patient_id","pt_path","source_split"]} for r in rows])

    # aggregate patient mean
    by_patient = {}
    for r in rows:
        by_patient.setdefault(r["patient_id"], []).append(r["emb"])

    pat_rows = []
    for pid, embs in by_patient.items():
        embs = np.stack(embs, axis=0)
        pat_rows.append({
            "patient_id": pid,
            "n_slides": int(embs.shape[0]),
            "emb": embs.mean(axis=0).astype(np.float32),
        })
    pat_df = pd.DataFrame(pat_rows)

    # record which source splits a patient appears in
    pat_splits = slide_df.groupby("patient_id")["source_split"] \
        .apply(lambda x: ";".join(sorted(set(x.tolist())))).reset_index()
    pat_splits = pat_splits.rename(columns={"source_split": "source_splits"})

    return pat_df, slide_df, pat_splits, common_dim


# -------------------------
# splitting helpers
# -------------------------
def make_internal_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    """
    site-preserved folds for internal CV.
    group = site
    stratify by event if possible.
    """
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


def alpha_grid_search_cv(df, X, y, folds, alpha_grid):
    uniq = sorted(np.unique(folds).tolist())
    best_alpha, best_mean = None, -1.0
    alpha2scores = {}

    for a in alpha_grid:
        scores = []
        for k in uniq:
            te = (folds == k)
            tr = ~te
            model = CoxPHSurvivalAnalysis(alpha=float(a))
            model.fit(X[tr], y[tr])
            risk = model.predict(X[te])
            scores.append(cindex(y[te], risk))
        alpha2scores[float(a)] = scores
        m = float(np.mean(scores))
        if m > best_mean:
            best_mean, best_alpha = m, float(a)

    return best_alpha, alpha2scores


# -------------------------
# main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_5fold_csv", type=str, required=True,
                    help="Your prepared CSV: BRCA_DSS_labels_5fold.csv (patient_id,site,event,time,fold)")
    ap.add_argument("--slide_pt_dir", type=str, action="append", required=True,
                    help="Pass train/val/test TITAN_slide_pt dirs (can be repeated).")
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--protocol", type=str, default="titan_cv",
                    choices=["titan_cv", "holdout_test"],
                    help="titan_cv: use fold column directly (standard TITAN). "
                         "holdout_test: keep source_split=test as final test; CV only on train+val to pick alpha.")
    ap.add_argument("--internal_cv_splits", type=int, default=5,
                    help="Only used for holdout_test protocol: internal site-preserved CV on train+val.")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--tumor_only", action="store_true")
    ap.add_argument("--l2_norm", action="store_true")
    ap.add_argument("--skip_train", action="store_true",
                    help="Prepare/merge/check only; do not train/eval.")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    # 1) labels (already folded by TITAN-style site-preserved)
    lab = pd.read_csv(args.labels_5fold_csv)
    need = ["patient_id", "site", "event", "time", "fold"]
    for c in need:
        if c not in lab.columns:
            raise ValueError(f"Missing column {c} in {args.labels_5fold_csv}. Found: {lab.columns.tolist()}")

    lab["patient_id"] = lab["patient_id"].astype(str).str.slice(0, 12)
    lab["event"] = pd.to_numeric(lab["event"], errors="coerce").astype("Int64")
    lab["time"] = pd.to_numeric(lab["time"], errors="coerce")
    lab["fold"] = pd.to_numeric(lab["fold"], errors="coerce").astype("Int64")
    lab = lab.dropna(subset=["patient_id", "event", "time", "fold"]).copy()
    lab["event"] = lab["event"].astype(int)
    lab["fold"] = lab["fold"].astype(int)

    # 2) slide pt -> patient emb
    pt_files = collect_pt_files(args.slide_pt_dir, recursive=True)
    print(f"[INFO] Found pt files: {len(pt_files)}")
    pat_df, slide_df, pat_splits, dim = build_patient_embeddings(pt_files, tumor_only=args.tumor_only)

    # save indices for debugging
    slide_df.to_csv(out_dir / "slides_index_with_source_split.csv", index=False)
    pat_splits.to_csv(out_dir / "patients_source_splits.csv", index=False)

    # save patient embeddings as npz (fast reload)
    np.savez_compressed(out_dir / "patient_embeddings.npz",
                        patient_id=pat_df["patient_id"].to_numpy(),
                        emb=np.stack(pat_df["emb"].to_list(), axis=0))
    pat_meta = pat_df[["patient_id", "n_slides"]].merge(pat_splits, on="patient_id", how="left")
    pat_meta.to_csv(out_dir / "patient_embedding_meta.csv", index=False)

    # 3) merge label + patient embedding meta
    merged = lab.merge(pat_meta, on="patient_id", how="inner")
    merged.to_csv(out_dir / "matched_labels_patients.csv", index=False)
    print(f"[INFO] Matched patients: {len(merged)} / labels={len(lab)} ; events={int(merged['event'].sum())}")

    # build X in merged order
    pid2emb = {r["patient_id"]: r["emb"] for _, r in pat_df.iterrows()}
    X = np.stack([pid2emb[pid] for pid in merged["patient_id"].tolist()], axis=0).astype(np.float32)
    if args.l2_norm:
        X = l2_norm_rows(X)
    y = to_structured_y(merged["event"].to_numpy(), merged["time"].to_numpy())

    if args.skip_train:
        print("[INFO] --skip_train enabled: prepared embeddings+merged tables only.")
        return

    alpha_grid = np.logspace(1, 5, 25)

    if args.protocol == "titan_cv":
        # Standard TITAN: use provided fold (site-preserved)
        folds = merged["fold"].to_numpy().astype(int)
        best_alpha, alpha2scores = alpha_grid_search_cv(merged, X, y, folds, alpha_grid)
        best_scores = alpha2scores[best_alpha]
        mean_ci, std_ci = float(np.mean(best_scores)), float(np.std(best_scores))

        # OOF risk
        oof = np.full(len(X), np.nan, dtype=float)
        for k in sorted(np.unique(folds).tolist()):
            te = (folds == k)
            tr = ~te
            model = CoxPHSurvivalAnalysis(alpha=float(best_alpha))
            model.fit(X[tr], y[tr])
            oof[te] = model.predict(X[te])

        out_pred = merged[["patient_id", "site", "event", "time", "fold", "n_slides", "source_splits"]].copy()
        out_pred["risk_oof"] = oof
        out_pred.to_csv(out_dir / "oof_predictions.csv", index=False)

        summary = {
            "protocol": "titan_cv",
            "n_matched": int(len(merged)),
            "n_events": int(merged["event"].sum()),
            "embedding_dim": int(dim),
            "tumor_only": bool(args.tumor_only),
            "l2_norm": bool(args.l2_norm),
            "alpha_grid": [float(a) for a in alpha_grid],
            "best_alpha": float(best_alpha),
            "best_alpha_fold_cindex": [float(x) for x in best_scores],
            "best_alpha_mean_cindex": mean_ci,
            "best_alpha_std_cindex": std_ci,
        }
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
        print(f"[DONE] TITAN-CV best_alpha={best_alpha:.6g}, C-index={mean_ci:.4f}±{std_ci:.4f}")

    else:
        # Hold-out test: define test patients by where their slides came from
        # Rule: any patient whose source_splits contains 'test' -> test
        is_test = merged["source_splits"].fillna("").str.contains(r"\btest\b")
        df_trv = merged[~is_test].reset_index(drop=True)
        df_te  = merged[is_test].reset_index(drop=True)

        if len(df_te) < 20:
            print("[WARN] very few test patients detected by source_splits. "
                  "If this is unintended, check your pt dirs or naming.")

        # build X,y for trv/te
        X_trv = np.stack([pid2emb[pid] for pid in df_trv["patient_id"].tolist()], axis=0).astype(np.float32)
        X_te  = np.stack([pid2emb[pid] for pid in df_te["patient_id"].tolist()], axis=0).astype(np.float32)
        if args.l2_norm:
            X_trv = l2_norm_rows(X_trv)
            X_te  = l2_norm_rows(X_te)
        y_trv = to_structured_y(df_trv["event"].to_numpy(), df_trv["time"].to_numpy())
        y_te  = to_structured_y(df_te["event"].to_numpy(), df_te["time"].to_numpy())

        # internal CV folds on train+val, site-preserved
        df_trv = df_trv.copy()
        df_trv["internal_fold"] = make_internal_folds(df_trv, n_splits=args.internal_cv_splits, seed=args.seed)
        folds = df_trv["internal_fold"].to_numpy().astype(int)

        best_alpha, alpha2scores = alpha_grid_search_cv(df_trv, X_trv, y_trv, folds, alpha_grid)
        best_scores = alpha2scores[best_alpha]
        mean_cv, std_cv = float(np.mean(best_scores)), float(np.std(best_scores))

        # train final on all train+val, eval once on test
        model = CoxPHSurvivalAnalysis(alpha=float(best_alpha))
        model.fit(X_trv, y_trv)
        risk_te = model.predict(X_te)
        ci_te = cindex(y_te, risk_te)

        # save
        df_te_out = df_te[["patient_id", "site", "event", "time", "fold", "n_slides", "source_splits"]].copy()
        df_te_out["risk"] = risk_te
        df_te_out.to_csv(out_dir / "holdout_test_predictions.csv", index=False)

        summary = {
            "protocol": "holdout_test",
            "n_trv": int(len(df_trv)),
            "n_te": int(len(df_te)),
            "events_trv": int(df_trv["event"].sum()),
            "events_te": int(df_te["event"].sum()),
            "embedding_dim": int(dim),
            "tumor_only": bool(args.tumor_only),
            "l2_norm": bool(args.l2_norm),
            "alpha_grid": [float(a) for a in alpha_grid],
            "best_alpha": float(best_alpha),
            "internal_cv_fold_cindex": [float(x) for x in best_scores],
            "internal_cv_mean_cindex": mean_cv,
            "internal_cv_std_cindex": std_cv,
            "holdout_test_cindex": float(ci_te),
        }
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
        print(f"[DONE] HOLDOUT: best_alpha={best_alpha:.6g}, internal_CV={mean_cv:.4f}±{std_cv:.4f}, test_C-index={ci_te:.4f}")


if __name__ == "__main__":
    main()


