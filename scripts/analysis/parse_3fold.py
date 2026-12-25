#!/usr/bin/env python3
"""Aggregate 3-fold rerun results into CSV tables.

Walks analysis/logs_2005q3_3fold_fold{1,2,3}/<model_dir>/seed_<N>/ for the
twelve run_model.py-based models (10 baselines + TAPE + HET-FiLM) and
analysis/logs_2005q3_3fold_fold{1,2,3}/heterformer/ for Heterformer's
pretrain+stage2 pipeline. Produces two CSVs:

  1. results_3fold_perfold.csv — one row per (model, fold)
       Model, Fold, Seeds Done, Test AUC/AP/MAE/RMSE/R2 mean±std, Source dir
  2. results_3fold_summary.csv — one row per model aggregated across folds
       Model, Folds Covered, MAE/RMSE/R2 mean+std across the per-fold means
       (standard k-fold uncertainty: between-fold variability, not within-fold
       seed variability).

Usage:
    python scripts/analysis/parse_3fold.py \
        [--root analysis] [--out_dir analysis] \
        [--models "GCN,HET-FiLM"] [--folds 1,2,3]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple


# --- Model registry --------------------------------------------------------
# (display_name, dir_name_under_fold)
# dir_name matches LOG_ROOT suffix used by the 3-fold PBSes.
HGT_FAMILY = [
    ("GCN",       "gcn_concat_ns"),
    ("GAT",       "gat_concat_ns"),
    ("R-GCN",     "rgcn_concat_ns"),
    ("HAN",       "han_concat_ns"),
    ("DySAT",     "dysat_concat_ns"),
    ("HTGNN",     "htgnn_tuned_concat_ns"),
    ("SE-HTGNN",  "sehtgnn_std_noew_concat_ns"),
    ("DHGAS",     "dhspace_concat_ns"),
    ("CasMLN",    "cmln_noew_concat_ns"),
    ("HGT+",      "hgtplus_unified_concat_ns"),              # paper-faithful RTE
    ("TAPE",      "tape_concat768_deberta_s64"),             # snapshot HGT+ (3-ch DeBERTa)
    ("HET-FiLM",  "hetfilm_concat_nores_nopos_pilot10"),
]
HETERFORMER_DIR = "heterformer"


# --- JSON extraction -------------------------------------------------------
def _read_hgt_json(path: Path) -> Optional[Dict[str, float]]:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    s1 = d.get("train_stats", {}).get("stage1", {})
    s2 = d.get("train_stats", {}).get("stage2", {})
    out: Dict[str, float] = {}
    for k_src, k_dst in [("test_mae_entry", "mae"),
                         ("test_rmse_entry", "rmse"),
                         ("test_r2_entry", "r2")]:
        if k_src in s2:
            out[k_dst] = float(s2[k_src])
    for k_src, k_dst in [("test_entry_auc", "auc"),
                         ("test_entry_ap", "ap")]:
        if k_src in s1:
            out[k_dst] = float(s1[k_src])
    return out if out else None


def _read_heterformer_json(path: Path) -> Optional[Dict[str, float]]:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    test = d.get("test", {})
    if not test:
        return None
    return {"mae": float(test.get("mae", 0.0)),
            "rmse": float(test.get("rmse", 0.0)),
            "r2": float(test.get("r2", float("nan")))}


# --- Per-fold aggregation --------------------------------------------------
def _agg(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    m = mean(values)
    s = stdev(values) if len(values) > 1 else 0.0
    return m, s


def collect_hgt_family(root: Path, fold: int, dir_name: str) -> Dict[str, object]:
    model_dir = root / f"logs_2005q3_3fold_fold{fold}" / dir_name
    seed_dirs = sorted(model_dir.glob("seed_*"))
    # CasMLN uses amp_3 nesting
    if not seed_dirs:
        amp_sub = model_dir / "amp_3"
        if amp_sub.exists():
            seed_dirs = sorted(amp_sub.glob("seed_*"))
            model_dir = amp_sub
    metrics: Dict[str, List[float]] = {k: [] for k in ("mae", "rmse", "r2", "auc", "ap")}
    seeds_done = 0
    for sd in seed_dirs:
        p = sd / "hgt_plus_edge_weight_results.json"
        if not p.is_file():
            continue
        m = _read_hgt_json(p)
        if m is None:
            continue
        for k, v in m.items():
            metrics[k].append(v)
        seeds_done += 1
    stats: Dict[str, object] = {}
    for k, vs in metrics.items():
        mu, sd = _agg(vs)
        stats[f"{k}_mean"] = mu
        stats[f"{k}_std"] = sd
    stats["seeds_done"] = seeds_done
    try:
        stats["source_dir"] = str(model_dir.relative_to(root)) if model_dir.exists() else dir_name
    except ValueError:
        stats["source_dir"] = str(model_dir)
    return stats


def collect_heterformer(root: Path, fold: int) -> Dict[str, object]:
    base = root / f"logs_2005q3_3fold_fold{fold}" / HETERFORMER_DIR
    stats: Dict[str, object] = {
        **{f"{k}_mean": float("nan") for k in ("mae", "rmse", "r2", "auc", "ap")},
        **{f"{k}_std": float("nan") for k in ("mae", "rmse", "r2", "auc", "ap")},
    }
    stats["seeds_done"] = 0
    try:
        stats["source_dir"] = str(base.relative_to(root)) if base.exists() else HETERFORMER_DIR
    except ValueError:
        stats["source_dir"] = str(base)
    # Prefer fine-tuned Stage-2 output; fall back to frozen if that's all we have.
    for cand in (base / "eval_stage2_finetune" / "overall_metrics.json",
                 base / "eval_stage2" / "overall_metrics.json"):
        if not cand.is_file():
            continue
        m = _read_heterformer_json(cand)
        if m is None:
            continue
        stats["mae_mean"] = m["mae"]
        stats["rmse_mean"] = m["rmse"]
        stats["r2_mean"] = m["r2"]
        stats["mae_std"] = 0.0
        stats["rmse_std"] = 0.0
        stats["r2_std"] = 0.0
        stats["seeds_done"] = 1
        try:
            stats["source_dir"] = str(cand.parent.relative_to(root))
        except ValueError:
            stats["source_dir"] = str(cand.parent)
        return stats
    return stats


# --- CSV writers -----------------------------------------------------------
PERFOLD_COLS = [
    "Model", "Fold", "Seeds Done",
    "Test AUC", "Test AUC std",
    "Test AP",  "Test AP std",
    "Test MAE", "Test MAE std",
    "Test RMSE", "Test RMSE std",
    "Test R2",  "Test R2 std",
    "Source dir",
]
SUMMARY_COLS = [
    "Model", "Folds Covered",
    "MAE mean (across folds)",  "MAE std (across folds)",
    "RMSE mean (across folds)", "RMSE std (across folds)",
    "R2 mean (across folds)",   "R2 std (across folds)",
]


def _fmt(x, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return ""
    return f"{x:.{digits}f}"


def write_perfold(rows: List[Dict], out_path: Path) -> None:
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PERFOLD_COLS)
        for r in rows:
            w.writerow([
                r["model"], r["fold"], r["seeds_done"],
                _fmt(r["auc_mean"]),  _fmt(r["auc_std"]),
                _fmt(r["ap_mean"]),   _fmt(r["ap_std"]),
                _fmt(r["mae_mean"]),  _fmt(r["mae_std"]),
                _fmt(r["rmse_mean"]), _fmt(r["rmse_std"]),
                _fmt(r["r2_mean"]),   _fmt(r["r2_std"]),
                r["source_dir"],
            ])


def write_summary(rows: List[Dict], out_path: Path) -> None:
    by_model: Dict[str, List[Dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLS)
        for model, rs in by_model.items():
            valid = [r for r in rs if r["seeds_done"] > 0]
            if not valid:
                w.writerow([model, 0, "", "", "", "", "", ""])
                continue
            maes  = [r["mae_mean"]  for r in valid if r["mae_mean"]  == r["mae_mean"]]
            rmses = [r["rmse_mean"] for r in valid if r["rmse_mean"] == r["rmse_mean"]]
            r2s   = [r["r2_mean"]   for r in valid if r["r2_mean"]   == r["r2_mean"]]
            mae_m, mae_s = _agg(maes)
            rmse_m, rmse_s = _agg(rmses)
            r2_m, r2_s = _agg(r2s)
            w.writerow([
                model, len(valid),
                _fmt(mae_m),  _fmt(mae_s),
                _fmt(rmse_m), _fmt(rmse_s),
                _fmt(r2_m),   _fmt(r2_s),
            ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="analysis",
                    help="Root dir containing logs_2005q3_3fold_fold{1,2,3}/")
    ap.add_argument("--out_dir", default="analysis",
                    help="Where to write the two output CSVs")
    ap.add_argument("--models",
                    help="Optional comma-separated model display names to filter")
    ap.add_argument("--folds", default="1,2,3",
                    help="Comma-separated fold ids to include (default 1,2,3)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    model_filter = set(args.models.split(",")) if args.models else None

    rows: List[Dict] = []
    for display_name, dir_name in HGT_FAMILY:
        if model_filter and display_name not in model_filter:
            continue
        for fold in folds:
            stats = collect_hgt_family(root, fold, dir_name)
            rows.append({"model": display_name, "fold": fold, **stats})

    if not model_filter or "Heterformer" in model_filter:
        for fold in folds:
            stats = collect_heterformer(root, fold)
            rows.append({"model": "Heterformer", "fold": fold, **stats})

    perfold_path = out_dir / "results_3fold_perfold.csv"
    summary_path = out_dir / "results_3fold_summary.csv"
    write_perfold(rows, perfold_path)
    write_summary(rows, summary_path)
    print(f"[parse_3fold] wrote {perfold_path}")
    print(f"[parse_3fold] wrote {summary_path}")

    # Terminal summary
    print()
    print(f"{'Model':12s}  {'Fold':4s}  {'n':>3s}  {'MAE':>10s}  {'RMSE':>10s}  {'R2':>10s}")
    for r in rows:
        print(f"{r['model']:12s}  {r['fold']:>4d}  {r['seeds_done']:>3d}  "
              f"{_fmt(r['mae_mean']):>10s}  {_fmt(r['rmse_mean']):>10s}  {_fmt(r['r2_mean']):>10s}")


if __name__ == "__main__":
    sys.exit(main() or 0)
