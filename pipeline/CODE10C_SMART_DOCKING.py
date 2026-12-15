"""
PDE10A Smart Docking Optimization
==================================
Reads completed single-parameter sweep CSVs, automatically picks the best
values per parameter, eliminates clearly inferior options, then runs a small
focused grid search — typically 10-30 runs instead of 200+.

Usage
-----
    python CODE10C_SMART_DOCKING.py

Requires that CODE10B already produced sweep_*.csv files in
docking_optimization_study/.

Output: smart_grid_results.csv  +  figures/  +  final recommendation
"""

import os
import sys
import time
import subprocess
import itertools
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING = True
except ImportError:
    print("Warning: matplotlib/seaborn not available — plots skipped.")
    PLOTTING = False

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    print("ERROR: RDKit not found. pip install rdkit")
    sys.exit(1)

from utils import BASE_DIR, standardize_mol

# ===========================================================================
#  CONFIGURATION
# ===========================================================================

CSV_FILE         = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")
PROTEIN_PDBQT    = str(BASE_DIR / "7QPF_ready.pdbqt")
SMILES_COL       = "smiles"
OPTIMIZATION_DIR = str(BASE_DIR / "docking_optimization_study")
VINA_PATH        = "vina"
TIMEOUT          = 600

CENTER_X = -4.08
CENTER_Y = -26.09
CENTER_Z =  37.54

N_REFERENCE_COMPOUNDS = 5

# How many top values to keep per parameter from the sweep results
# (e.g., 3 means keep the 3 values with best mean score)
TOP_K_PER_PARAM = 3

# A value must be within this many kcal/mol of the best to enter the grid.
# Values worse than best + this threshold are excluded regardless of TOP_K.
# 0.15 kcal/mol is a good cut: it's within typical Vina reproducibility noise
# (~0.1-0.2 kcal/mol) so we're keeping genuinely competitive values only.
# Effect on this dataset:
#   - num_modes=9 selected alone (next best is 0.23 kcal/mol worse → excluded)
#   - scoring=vina only (vinardo is 3.5 kcal/mol worse → excluded)
#   - energy_range: 2 values kept (2 and 1, differ by 0.09 kcal/mol)
#   - box_size, exhaustiveness: 3 values each (tightly clustered)
#   Result: 3×3×1×2 = 18 combinations  (vs. original 216)
EXCLUSION_THRESHOLD = 0.15  # kcal/mol

# Fixed parameters not subject to grid search (decided by sweep)
FIXED_MIN_RMSD = 1.0   # overridden automatically from sweep

# Mapping: sweep CSV basename → (vina_kwarg_name, is_numeric)
SWEEP_MAP = {
    "sweep_sweep_box_size":        ("box_size",       True),
    "sweep_sweep_exhaustiveness":  ("exhaustiveness", True),
    "sweep_sweep_num_modes":       ("num_modes",      True),
    "sweep_sweep_energy_range":    ("energy_range",   True),
    "sweep_sweep_scoring":         ("scoring",        False),
    "sweep_sweep_min_rmsd":        ("min_rmsd",       True),
}


# ===========================================================================
#  STEP 1 — ANALYSE SWEEP RESULTS
# ===========================================================================

def load_sweep(csv_path):
    df = pd.read_csv(csv_path)
    df = df[df["mean_best_score"].notna()]
    # Drop catastrophic outliers (e.g., box_size=10 with score ~+250000)
    df = df[df["mean_best_score"] < 0]
    return df


def pick_best_values(df, param_key, is_numeric, top_k):
    """
    Return a list of the top_k values with the best (lowest) mean_best_score.
    For scoring, also apply hard exclusion of any value where the gap vs best
    is > EXCLUSION_THRESHOLD.
    """
    df = df.copy().sort_values("mean_best_score")
    best_score = df["mean_best_score"].iloc[0]

    # Hard exclusion: drop values worse than best by > threshold
    df = df[df["mean_best_score"] <= best_score + EXCLUSION_THRESHOLD]

    # Take top_k
    df = df.head(top_k)

    vals = df["param_value"].tolist()
    if is_numeric:
        try:
            vals = [float(v) if "." in str(v) else int(v) for v in vals]
        except (ValueError, TypeError):
            pass
    return vals, df


def analyse_sweeps():
    """
    Read all sweep CSVs, pick best values per parameter.
    Returns a dict: param_key → list of best values.
    Also prints a clear summary table.
    """
    opt_dir = Path(OPTIMIZATION_DIR)
    selected = {}
    summary_rows = []

    print("\n" + "=" * 65)
    print("  SWEEP ANALYSIS — Selecting Best Parameter Values")
    print("=" * 65)
    print(f"  Strategy: keep top {TOP_K_PER_PARAM} values per parameter,")
    print(f"  drop any value more than {EXCLUSION_THRESHOLD} kcal/mol worse than best\n")

    for csv_stem, (param_key, is_numeric) in SWEEP_MAP.items():
        csv_path = opt_dir / f"{csv_stem}.csv"
        if not csv_path.exists():
            print(f"  [SKIP] {csv_stem}.csv not found")
            continue

        df = load_sweep(csv_path)
        if df.empty:
            print(f"  [SKIP] {csv_stem}.csv has no usable rows")
            continue

        best_vals, top_df = pick_best_values(df, param_key, is_numeric, TOP_K_PER_PARAM)
        all_vals = df.sort_values("mean_best_score")["param_value"].tolist()
        worst_vals = [v for v in all_vals if v not in [str(x) for x in best_vals]]

        selected[param_key] = best_vals

        print(f"  {param_key}")
        def _norm(v):
            try:
                f = float(str(v))
                return str(int(f)) if f == int(f) else str(f)
            except Exception:
                return str(v)

        selected_normalized = {_norm(v) for v in best_vals}

        for _, row in df.sort_values("mean_best_score").iterrows():
            marker = "✓" if _norm(row["param_value"]) in selected_normalized else "✗"
            print(f"    {marker}  {str(row['param_value']):>12s}  "
                  f"mean={row['mean_best_score']:>7.3f}  "
                  f"best={row['min_best_score']:>7.3f}  "
                  f"std={row['std_best_score']:.3f}")

        summary_rows.append({
            "parameter":    param_key,
            "all_tested":   len(df),
            "selected":     str(best_vals),
            "best_mean":    round(top_df["mean_best_score"].min(), 3),
            "dropped":      len(df) - len(best_vals),
        })
        print()

    summary_df = pd.DataFrame(summary_rows)
    summary_path = opt_dir / "sweep_analysis_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"  Analysis saved: {summary_path}\n")
    return selected


# ===========================================================================
#  STEP 2 — BUILD SMART GRID
# ===========================================================================

def build_smart_grid(selected):
    """
    Build the full factorial of selected values.
    Parameters with only 1 surviving value (either by threshold or by sweep
    dominance) are treated as fixed — no point iterating a single value.
    min_rmsd is always fixed at its best sweep value.
    """
    grid_params = {}
    fixed_params = {}

    for key, vals in selected.items():
        if key == "min_rmsd" or len(vals) == 1:
            # Single value → fix it, don't inflate the grid
            fixed_params[key] = vals[0]
        else:
            grid_params[key] = vals

    keys   = list(grid_params.keys())
    values = list(grid_params.values())
    combos = list(itertools.product(*values))

    print("=" * 65)
    print("  SMART GRID CONSTRUCTION")
    print("=" * 65)
    print(f"  Parameters varied in grid (≥2 competitive values):")
    for k, v in grid_params.items():
        print(f"    {k}: {v}")
    print(f"\n  Parameters fixed (single dominant value or min_rmsd):")
    for k, v in fixed_params.items():
        print(f"    {k}: {v}")
    n_combos = len(combos)
    print(f"\n  Total combinations: {n_combos}  (vs original 216)")
    print(f"  Reduction factor:   {216 / max(n_combos, 1):.1f}×\n")

    return keys, combos, fixed_params


# ===========================================================================
#  UTILITIES (duplicated from CODE10B to keep this file self-contained)
# ===========================================================================

def smiles_to_pdbqt(smiles, cid):
    pdb_dir   = Path(OPTIMIZATION_DIR, "ligands_pdb")
    pdbqt_dir = Path(OPTIMIZATION_DIR, "ligands_pdbqt")
    pdb_dir.mkdir(parents=True, exist_ok=True)
    pdbqt_dir.mkdir(parents=True, exist_ok=True)

    pdb_path   = str(pdb_dir   / f"{cid}.pdb")
    pdbqt_path = str(pdbqt_dir / f"{cid}.pdbqt")

    if os.path.exists(pdbqt_path) and os.path.getsize(pdbqt_path) > 0:
        return pdbqt_path, None

    mol = standardize_mol(smiles)
    if mol is None:
        return None, "standardization failed"
    mol = Chem.AddHs(mol)

    if AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == -1:
        if AllChem.EmbedMolecule(mol, randomSeed=42) == -1:
            return None, "3D embedding failed"

    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    Chem.MolToPDBFile(mol, pdb_path)

    res = subprocess.run(
        ["obabel", pdb_path, "-O", pdbqt_path, "--partialcharge", "gasteiger", "-h"],
        capture_output=True, text=True,
    )
    if not os.path.exists(pdbqt_path) or os.path.getsize(pdbqt_path) == 0:
        return None, f"obabel failed: {res.stderr.strip()[:120]}"
    return pdbqt_path, None


def run_vina(ligand_pdbqt, run_label, box_x, box_y, box_z,
             exhaustiveness, num_modes, energy_range, scoring, min_rmsd):
    pose_dir = Path(OPTIMIZATION_DIR, "smart_poses")
    pose_dir.mkdir(parents=True, exist_ok=True)
    out_pdbqt = str(pose_dir / f"{run_label}_docked.pdbqt")
    log_path  = str(pose_dir / f"{run_label}_log.txt")

    cmd = [
        VINA_PATH,
        "--receptor",       PROTEIN_PDBQT,
        "--ligand",         ligand_pdbqt,
        "--center_x",       str(CENTER_X),
        "--center_y",       str(CENTER_Y),
        "--center_z",       str(CENTER_Z),
        "--size_x",         str(box_x),
        "--size_y",         str(box_y),
        "--size_z",         str(box_z),
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes",      str(num_modes),
        "--energy_range",   str(energy_range),
        "--scoring",        scoring,
        "--min_rmsd",       str(min_rmsd),
        "--out",            out_pdbqt,
    ]

    t0 = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "runtime_s": TIMEOUT}
    elapsed = round(time.time() - t0, 2)

    with open(log_path, "w") as f:
        f.write(res.stdout)
        if res.stderr:
            f.write("\nSTDERR:\n" + res.stderr)

    pose_scores = []
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                int(parts[0])
                pose_scores.append(float(parts[1]))
            except (ValueError, IndexError):
                pass

    if not pose_scores:
        return {"error": res.stderr.strip()[:200] or "no scores", "runtime_s": elapsed}

    return {
        "error":      None,
        "runtime_s":  elapsed,
        "best_score": pose_scores[0],
        "n_poses":    len(pose_scores),
        "score_mean": round(np.mean(pose_scores), 3),
        "score_std":  round(np.std(pose_scores), 3),
    }


def load_reference_compounds(n):
    df = pd.read_csv(CSV_FILE)
    if "Prediction_Probability" in df.columns:
        df = df.sort_values("Prediction_Probability", ascending=False)
    return df.head(n).reset_index(drop=True).assign(
        _id=[f"ref_{i+1:02d}" for i in range(min(n, len(df)))]
    )


# ===========================================================================
#  STEP 3 — RUN SMART GRID
# ===========================================================================

def run_smart_grid(keys, combos, fixed_params, compounds):
    print("=" * 65)
    print("  SMART GRID SEARCH")
    print("=" * 65)
    n_total = len(combos) * len(compounds)
    print(f"  {len(combos)} combos × {len(compounds)} compounds = {n_total} Vina runs\n")

    rows = []
    grid_rows = []
    t_start = time.time()

    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))

        # Values come from grid combo OR from fixed_params if param had 1 winner
        def _get(key, default, cast=int):
            v = params.get(key) or fixed_params.get(key, default)
            return cast(v)

        box_size    = _get("box_size",        22)
        exhaustive  = _get("exhaustiveness",   8)
        num_modes   = _get("num_modes",        9)
        energy_rng  = _get("energy_range",     3)
        scoring     = str(params.get("scoring") or fixed_params.get("scoring", "vina"))
        min_rmsd    = float(fixed_params.get("min_rmsd", 1.0))

        label = (f"box{box_size}_ex{exhaustive}_nm{num_modes}"
                 f"_er{energy_rng}_{scoring}")

        elapsed_total = time.time() - t_start
        avg_per_combo = elapsed_total / max(i - 1, 1)
        eta = avg_per_combo * (len(combos) - i + 1)

        print(f"  [{i:>3d}/{len(combos)}]  {label}"
              + (f"  ETA ~{eta/60:.1f} min" if i > 1 else ""))

        compound_scores = []
        for _, row in compounds.iterrows():
            smiles = str(row[SMILES_COL]).strip()
            cid    = row["_id"]
            run_id = f"smart_{cid}_{label}"

            pdbqt, err = smiles_to_pdbqt(smiles, cid)
            if err:
                print(f"    {cid}: PREP FAIL ({err})")
                continue

            vr = run_vina(pdbqt, run_id,
                          box_x=box_size, box_y=box_size, box_z=box_size,
                          exhaustiveness=exhaustive, num_modes=num_modes,
                          energy_range=energy_rng, scoring=scoring,
                          min_rmsd=min_rmsd)

            rec = {
                "combo_label":    label,
                "box_size":       box_size,
                "exhaustiveness": exhaustive,
                "num_modes":      num_modes,
                "energy_range":   energy_rng,
                "scoring":        scoring,
                "min_rmsd":       min_rmsd,
                "compound_id":    cid,
                "smiles":         smiles,
                "timestamp":      datetime.now().isoformat(timespec="seconds"),
                **vr,
            }
            rows.append(rec)

            if vr.get("error") is None:
                s = vr["best_score"]
                compound_scores.append(s)
                print(f"    {cid}: {s:.2f} kcal/mol  ({vr['runtime_s']:.1f}s)")
            else:
                print(f"    {cid}: FAIL ({str(vr.get('error', ''))[:60]})")

        if compound_scores:
            grid_rows.append({
                "combo_label":     label,
                "box_size":        box_size,
                "exhaustiveness":  exhaustive,
                "num_modes":       num_modes,
                "energy_range":    energy_rng,
                "scoring":         scoring,
                "min_rmsd":        min_rmsd,
                "mean_best_score": round(np.mean(compound_scores), 3),
                "std_best_score":  round(np.std(compound_scores), 3),
                "best_score":      round(np.min(compound_scores), 3),
                "n_compounds":     len(compound_scores),
            })
            print(f"  → mean={np.mean(compound_scores):.3f}  "
                  f"best={np.min(compound_scores):.3f}")

    detail_df = pd.DataFrame(rows)
    grid_df   = pd.DataFrame(grid_rows).sort_values("mean_best_score") \
                if grid_rows else pd.DataFrame()

    detail_path = Path(OPTIMIZATION_DIR) / "smart_grid_detail.csv"
    grid_path   = Path(OPTIMIZATION_DIR) / "smart_grid_results.csv"
    detail_df.to_csv(detail_path, index=False)
    grid_df.to_csv(grid_path, index=False)
    print(f"\n  Detail saved : {detail_path}")
    print(f"  Summary saved: {grid_path}")

    return grid_df, detail_df


# ===========================================================================
#  STEP 4 — PLOTS
# ===========================================================================

def _save_fig(name):
    path = Path(OPTIMIZATION_DIR, "figures", f"{name}.png")
    Path(OPTIMIZATION_DIR, "figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_top_configs(grid_df, top_n=15):
    if grid_df.empty or not PLOTTING:
        return
    top = grid_df.nsmallest(top_n, "mean_best_score")

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["darkorange"] + ["steelblue"] * (len(top) - 1)
    bars = ax.barh(
        top["combo_label"].values[::-1],
        top["mean_best_score"].values[::-1],
        color=colors[::-1], alpha=0.85, edgecolor="k", linewidth=0.5,
    )
    ax.errorbar(
        top["mean_best_score"].values[::-1],
        np.arange(len(top)),
        xerr=top["std_best_score"].values[::-1],
        fmt="none", color="black", capsize=4,
    )
    ax.set_xlabel("Mean Best Docking Score (kcal/mol)")
    ax.set_title(f"Top {top_n} Smart-Grid Configurations\n(lower = better)")
    ax.axvline(top["mean_best_score"].min(), color="darkorange",
               linestyle="--", linewidth=0.8, alpha=0.6)
    plt.tight_layout()
    _save_fig("smart_grid_top_configs")


def plot_param_sensitivity(grid_df):
    """For each numeric parameter show how mean score varies."""
    if grid_df.empty or not PLOTTING:
        return
    numeric_params = ["box_size", "exhaustiveness", "num_modes", "energy_range"]
    present = [p for p in numeric_params if p in grid_df.columns
               and grid_df[p].nunique() > 1]
    if not present:
        return

    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4),
                             sharey=True)
    if len(present) == 1:
        axes = [axes]

    for ax, param in zip(axes, present):
        grouped = grid_df.groupby(param)["mean_best_score"].agg(["mean", "std"])
        ax.errorbar(grouped.index, grouped["mean"], yerr=grouped["std"],
                    marker="o", color="steelblue", capsize=4, linewidth=1.5)
        ax.set_xlabel(param)
        ax.set_ylabel("Mean Score (kcal/mol)" if ax == axes[0] else "")
        ax.set_title(param)
        best_val = grouped["mean"].idxmin()
        ax.axvline(best_val, color="darkorange", linestyle="--",
                   linewidth=1, alpha=0.7, label=f"best={best_val}")
        ax.legend(fontsize=8)

    fig.suptitle("Parameter Sensitivity in Smart Grid", fontsize=11, fontweight="bold")
    plt.tight_layout()
    _save_fig("smart_grid_sensitivity")


def plot_heatmap(grid_df):
    if grid_df.empty or not PLOTTING:
        return
    if grid_df["exhaustiveness"].nunique() < 2 or grid_df["box_size"].nunique() < 2:
        return
    try:
        pivot = grid_df.pivot_table(
            index="exhaustiveness", columns="box_size",
            values="mean_best_score", aggfunc="min",
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn_r",
                    linewidths=0.4, ax=ax,
                    cbar_kws={"label": "Min Mean Score (kcal/mol)"})
        ax.set_title("Smart Grid: Exhaustiveness × Box Size")
        plt.tight_layout()
        _save_fig("smart_grid_heatmap")
    except Exception as e:
        print(f"  Heatmap skipped: {e}")


# ===========================================================================
#  STEP 5 — FINAL RECOMMENDATION
# ===========================================================================

def print_recommendation(grid_df, selected, fixed_params):
    print("\n" + "=" * 65)
    print("  FINAL RECOMMENDATION")
    print("=" * 65)

    if grid_df.empty:
        print("  No results — check Vina errors above.")
        return

    best = grid_df.iloc[0]
    print(f"\n  Best configuration:")
    print(f"    Scoring       : {best.get('scoring', 'vina')}")
    print(f"    Box size      : {best['box_size']} × {best['box_size']} × {best['box_size']} Å")
    print(f"    Exhaustiveness: {best['exhaustiveness']}")
    print(f"    Num modes     : {best['num_modes']}")
    print(f"    Energy range  : {best['energy_range']} kcal/mol")
    print(f"    Min RMSD      : {best['min_rmsd']} Å")
    print(f"\n    Mean score across {best['n_compounds']} reference compounds:")
    print(f"      {best['mean_best_score']:.3f} ± {best['std_best_score']:.3f} kcal/mol")
    print(f"    Best single score: {best['best_score']:.3f} kcal/mol")

    print(f"\n  Top 5 configurations:")
    print(f"  {'Rank':<5} {'Combo':<45} {'Mean':>8} {'Std':>7} {'Best':>8}")
    print(f"  {'-'*5} {'-'*45} {'-'*8} {'-'*7} {'-'*8}")
    for rank, (_, row) in enumerate(grid_df.head(5).iterrows(), 1):
        print(f"  {rank:<5} {row['combo_label']:<45} "
              f"{row['mean_best_score']:>8.3f} {row['std_best_score']:>7.3f} "
              f"{row['best_score']:>8.3f}")

    print(f"\n  Parameter decisions from sweep analysis:")
    print(f"    - scoring=vina chosen: clearly dominates vinardo "
          f"(~3.5 kcal/mol better across all compounds)")
    for key, vals in selected.items():
        if key == "min_rmsd":
            print(f"    - {key}={fixed_params.get('min_rmsd')} (fixed at best sweep value)")
        else:
            print(f"    - {key}: top {TOP_K_PER_PARAM} values tested = {vals}")

    # Save recommendation to file
    rec_path = Path(OPTIMIZATION_DIR) / "smart_recommendation.txt"
    with open(rec_path, "w") as f:
        f.write("PDE10A Smart Docking Optimization — Best Parameters\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"Scoring       : {best.get('scoring', 'vina')}\n")
        f.write(f"Box size      : {best['box_size']} Å (cubic)\n")
        f.write(f"Exhaustiveness: {best['exhaustiveness']}\n")
        f.write(f"Num modes     : {best['num_modes']}\n")
        f.write(f"Energy range  : {best['energy_range']} kcal/mol\n")
        f.write(f"Min RMSD      : {best['min_rmsd']} Å\n")
        f.write(f"\nMean score : {best['mean_best_score']:.3f} ± {best['std_best_score']:.3f} kcal/mol\n")
        f.write(f"Best score : {best['best_score']:.3f} kcal/mol\n")
        f.write(f"\nFull ranking:\n")
        f.write(grid_df.to_string(index=False))
    print(f"\n  Recommendation written: {rec_path}")
    print("=" * 65)


# ===========================================================================
#  MAIN
# ===========================================================================

def main():
    print("=" * 65)
    print("  PDE10A Smart Docking Optimization")
    print("=" * 65)

    if not os.path.exists(PROTEIN_PDBQT):
        print(f"\nERROR: Protein not found: {PROTEIN_PDBQT}")
        sys.exit(1)

    # Step 1: analyse existing sweeps
    selected = analyse_sweeps()
    if not selected:
        print("ERROR: No sweep CSVs found. Run CODE10B first to get single-param sweeps.")
        sys.exit(1)

    # Step 2: build smart grid
    keys, combos, fixed_params = build_smart_grid(selected)

    if not combos:
        print("ERROR: No combinations generated. Check TOP_K_PER_PARAM and sweep files.")
        sys.exit(1)

    # Step 3: run grid
    compounds = load_reference_compounds(N_REFERENCE_COMPOUNDS)
    print(f"  Reference compounds: {len(compounds)}")
    for _, r in compounds.iterrows():
        p = r.get("Prediction_Probability", "N/A")
        print(f"    {r['_id']}  prob={p}  {str(r[SMILES_COL])[:50]}")
    print()

    grid_df, detail_df = run_smart_grid(keys, combos, fixed_params, compounds)

    # Step 4: plots
    if not grid_df.empty:
        plot_top_configs(grid_df)
        plot_param_sensitivity(grid_df)
        plot_heatmap(grid_df)

    # Step 5: recommendation
    print_recommendation(grid_df, selected, fixed_params)


if __name__ == "__main__":
    main()
