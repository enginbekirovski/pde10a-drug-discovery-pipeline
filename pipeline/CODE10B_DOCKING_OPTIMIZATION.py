"""
PDE10A Docking Parameter Optimization Study
============================================
Systematically evaluates every tunable AutoDock Vina parameter and records
results for thesis inclusion.

Study design
------------
1. Single-parameter sweeps  — vary one parameter at a time, hold others fixed
2. Multi-parameter grid search — best values from step 1, full factorial
3. Reproducibility test       — repeat best config N times, report variance
4. Asymmetric box study       — rectangular boxes matching binding-pocket shape

Output
------
All results land in OPTIMIZATION_DIR (default: docking_optimization_study/).
  master_results.csv          — every single Vina run with full metadata
  sweep_<param>.csv           — per-parameter summary
  grid_search_results.csv     — grid-search summary
  reproducibility_results.csv — repeat-run statistics
  figures/                    — PNG plots ready for thesis inclusion

REQUIREMENTS
------------
    pip install rdkit pandas matplotlib seaborn scipy
    sudo apt install openbabel autodock-vina -y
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
    import matplotlib.patches as mpatches
    import seaborn as sns
    from scipy import stats
    PLOTTING = True
except ImportError:
    print("Warning: matplotlib/seaborn/scipy not available — plots skipped.")
    PLOTTING = False

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcTPSA
except ImportError:
    print("ERROR: RDKit not found. pip install rdkit")
    sys.exit(1)

from utils import BASE_DIR, standardize_mol

# ===========================================================================
#  CONFIGURATION
# ===========================================================================

CSV_FILE      = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")
PROTEIN_PDBQT = str(BASE_DIR / "7QPF_ready.pdbqt")
SMILES_COL    = "smiles"

# Known binding-site centre (ChimeraX: measure center :EFJ)
CENTER_X = -4.08
CENTER_Y = -26.09
CENTER_Z =  37.54

# Number of reference compounds used throughout the study
#   Fewer = faster; 5-10 gives statistically meaningful results
N_REFERENCE_COMPOUNDS = 5

VINA_PATH      = "vina"
TIMEOUT        = 600          # seconds per Vina call
OPTIMIZATION_DIR = str(BASE_DIR / "docking_optimization_study")

# ---------------------------------------------------------------------------
#  DEFAULT parameter values (used as "held fixed" during single sweeps)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "box_size_x":    22,
    "box_size_y":    22,
    "box_size_z":    22,
    "exhaustiveness": 8,
    "num_modes":      9,
    "energy_range":   3,
    "scoring":       "vina",
    "min_rmsd":       1.0,
}

# ---------------------------------------------------------------------------
#  PARAMETER GRIDS — edit freely
# ---------------------------------------------------------------------------

# 1. Cubic box sizes (Å)
SWEEP_BOX_SIZES = [10, 14, 18, 20, 22, 24, 26, 30, 35, 40]

# 2. Exhaustiveness (search thoroughness)
SWEEP_EXHAUSTIVENESS = [1, 4, 8, 12, 16, 24, 32]

# 3. Number of output modes (poses)
SWEEP_NUM_MODES = [1, 3, 5, 9, 15, 20]

# 4. Energy range (kcal/mol clustering window)
SWEEP_ENERGY_RANGE = [1, 2, 3, 4, 5, 6]

# 5. Scoring functions supported by AutoDock Vina ≥ 1.2
SWEEP_SCORING = ["vina", "vinardo"]

# 6. Pose-clustering RMSD threshold (Å)
SWEEP_MIN_RMSD = [0.5, 1.0, 1.5, 2.0, 3.0]

# 7. Asymmetric boxes — (size_x, size_y, size_z) reflecting pocket geometry
SWEEP_ASYMMETRIC_BOXES = [
    (16, 16, 16),
    (22, 22, 22),   # cubic baseline
    (30, 20, 20),
    (20, 30, 20),
    (20, 20, 30),
    (30, 30, 20),
    (30, 20, 30),
    (20, 30, 30),
    (30, 30, 30),
    (35, 25, 25),
    (25, 35, 25),
]

# 8. Grid search — best candidates from sweeps (edit after previewing results)
#    Each tuple is (box_size, exhaustiveness, num_modes, energy_range, scoring)
GRID_SEARCH_PARAMS = {
    "box_sizes":       [18, 22, 26, 30],
    "exhaustiveness":  [8, 16, 32],
    "num_modes":       [5, 9, 15],
    "energy_range":    [2, 3, 4],
    "scoring":         ["vina", "vinardo"],
}

# 9. Reproducibility — repeat this exact config N times
REPRODUCIBILITY_CONFIG = {**DEFAULTS}   # change after finding best params
N_REPRODUCIBILITY_REPEATS = 5

# ===========================================================================
#  UTILITIES
# ===========================================================================

def setup_dirs():
    for sub in ["ligands_pdb", "ligands_pdbqt", "poses", "figures"]:
        Path(OPTIMIZATION_DIR, sub).mkdir(parents=True, exist_ok=True)


def smiles_to_pdbqt(smiles, cid):
    """SMILES → 3-D PDB → PDBQT.  Returns (pdbqt_path, error_string)."""
    pdb_dir   = Path(OPTIMIZATION_DIR, "ligands_pdb")
    pdbqt_dir = Path(OPTIMIZATION_DIR, "ligands_pdbqt")
    pdb_path   = str(pdb_dir   / f"{cid}.pdb")
    pdbqt_path = str(pdbqt_dir / f"{cid}.pdbqt")

    # reuse if already generated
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


def run_vina(ligand_pdbqt, run_label,
             box_x, box_y, box_z,
             exhaustiveness, num_modes, energy_range, scoring, min_rmsd):
    """Run one Vina job.  Returns dict with score + timing metadata."""
    pose_dir = Path(OPTIMIZATION_DIR, "poses")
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

    # Parse all pose scores from Vina output table
    pose_scores = []
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                mode = int(parts[0])
                score = float(parts[1])
                pose_scores.append(score)
            except (ValueError, IndexError):
                pass

    if not pose_scores:
        return {"error": res.stderr.strip()[:200] or "no scores", "runtime_s": elapsed}

    result = {
        "error":       None,
        "runtime_s":   elapsed,
        "best_score":  pose_scores[0],
        "n_poses":     len(pose_scores),
        "score_pose1": pose_scores[0] if len(pose_scores) > 0 else None,
        "score_pose2": pose_scores[1] if len(pose_scores) > 1 else None,
        "score_pose3": pose_scores[2] if len(pose_scores) > 2 else None,
        "score_mean":  round(np.mean(pose_scores), 3),
        "score_std":   round(np.std(pose_scores), 3),
        "score_range": round(pose_scores[-1] - pose_scores[0], 3),
        "pose_scores_json": json.dumps(pose_scores),
    }
    return result


def calc_properties(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        return {
            "MW":       round(Descriptors.MolWt(mol), 2),
            "LogP":     round(Descriptors.MolLogP(mol), 2),
            "HBD":      Descriptors.NumHDonors(mol),
            "HBA":      Descriptors.NumHAcceptors(mol),
            "TPSA":     round(CalcTPSA(mol), 2),
            "RotBonds": Descriptors.NumRotatableBonds(mol),
        }
    except Exception:
        return {}


def load_reference_compounds(n):
    df = pd.read_csv(CSV_FILE)
    if "Prediction_Probability" in df.columns:
        df = df.sort_values("Prediction_Probability", ascending=False)
    df = df.head(n).reset_index(drop=True)
    df["_id"] = [f"ref_{i+1:02d}" for i in range(len(df))]
    return df


# ===========================================================================
#  MASTER RECORD
# ===========================================================================

master_rows = []   # accumulates every run throughout the study

def record(row: dict):
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    master_rows.append(row)


def save_master():
    path = Path(OPTIMIZATION_DIR) / "master_results.csv"
    pd.DataFrame(master_rows).to_csv(path, index=False)
    return path


# ===========================================================================
#  STUDY 1 — SINGLE-PARAMETER SWEEPS
# ===========================================================================

def run_sweep(study_name, param_name, param_values, compounds,
              extra_label_fn=None, override_fn=None):
    """
    Generic single-parameter sweep.

    param_name    : key in DEFAULTS to override
    param_values  : list of values to test
    override_fn   : optional callable(value) → dict of Vina kwargs
                    (use when a value maps to multiple kwargs, e.g. box)
    """
    print(f"\n{'='*60}")
    print(f"  SWEEP: {study_name}")
    print(f"{'='*60}")

    sweep_rows = []

    for val in param_values:
        kwargs = {
            "box_x":         DEFAULTS["box_size_x"],
            "box_y":         DEFAULTS["box_size_y"],
            "box_z":         DEFAULTS["box_size_z"],
            "exhaustiveness": DEFAULTS["exhaustiveness"],
            "num_modes":      DEFAULTS["num_modes"],
            "energy_range":   DEFAULTS["energy_range"],
            "scoring":        DEFAULTS["scoring"],
            "min_rmsd":       DEFAULTS["min_rmsd"],
        }
        if override_fn:
            kwargs.update(override_fn(val))
        else:
            # direct mapping: param_name → box_size_x/y/z or any Vina arg
            if param_name == "box_size":
                kwargs["box_x"] = kwargs["box_y"] = kwargs["box_z"] = val
            else:
                kwargs[param_name] = val

        label_str = extra_label_fn(val) if extra_label_fn else str(val)
        print(f"\n  {param_name} = {label_str}")

        compound_scores = []
        for _, row in compounds.iterrows():
            smiles = str(row[SMILES_COL]).strip()
            cid    = row["_id"]
            run_id = f"{study_name}_{cid}_{label_str}"

            pdbqt, err = smiles_to_pdbqt(smiles, cid)
            if err:
                print(f"    {cid}: PREP FAIL ({err})")
                continue

            vina_result = run_vina(pdbqt, run_id, **kwargs)
            props = calc_properties(smiles)

            base = {
                "study":      study_name,
                "param_name": param_name,
                "param_value": label_str,
                "compound_id": cid,
                "smiles":      smiles,
                **{f"param_{k}": v for k, v in kwargs.items()},
                **props,
                **vina_result,
            }
            record(base)

            if vina_result.get("error") is None:
                s = vina_result["best_score"]
                compound_scores.append(s)
                print(f"    {cid}: {s:.2f} kcal/mol  ({vina_result['runtime_s']:.1f}s)")
            else:
                print(f"    {cid}: FAIL ({vina_result['error'][:60]})")

        if compound_scores:
            sweep_rows.append({
                "param_value":       label_str,
                "n_compounds":       len(compound_scores),
                "mean_best_score":   round(np.mean(compound_scores), 3),
                "std_best_score":    round(np.std(compound_scores), 3),
                "min_best_score":    round(np.min(compound_scores), 3),
                "max_best_score":    round(np.max(compound_scores), 3),
                "median_best_score": round(np.median(compound_scores), 3),
            })
            print(f"  → mean = {np.mean(compound_scores):.3f}  "
                  f"std = {np.std(compound_scores):.3f}  "
                  f"best = {np.min(compound_scores):.3f}")

    sweep_df = pd.DataFrame(sweep_rows)
    out_csv  = Path(OPTIMIZATION_DIR) / f"sweep_{study_name}.csv"
    sweep_df.to_csv(out_csv, index=False)
    print(f"\n  Saved: {out_csv}")
    return sweep_df


# ===========================================================================
#  STUDY 2 — GRID SEARCH
# ===========================================================================

def run_grid_search(compounds):
    print(f"\n{'='*60}")
    print(f"  GRID SEARCH")
    print(f"{'='*60}")

    keys   = list(GRID_SEARCH_PARAMS.keys())
    values = list(GRID_SEARCH_PARAMS.values())
    combos = list(itertools.product(*values))
    print(f"  Total combinations: {len(combos)}  ×  {len(compounds)} compounds"
          f"  = {len(combos)*len(compounds)} Vina runs")

    grid_rows = []

    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        bs  = params["box_sizes"]
        exh = params["exhaustiveness"]
        nm  = params["num_modes"]
        er  = params["energy_range"]
        sc  = params["scoring"]

        label = f"box{bs}_ex{exh}_nm{nm}_er{er}_{sc}"
        print(f"\n  [{i:3d}/{len(combos)}]  {label}")

        compound_scores = []
        for _, row in compounds.iterrows():
            smiles = str(row[SMILES_COL]).strip()
            cid    = row["_id"]
            run_id = f"grid_{cid}_{label}"

            pdbqt, err = smiles_to_pdbqt(smiles, cid)
            if err:
                continue

            vr = run_vina(pdbqt, run_id,
                          box_x=bs, box_y=bs, box_z=bs,
                          exhaustiveness=exh, num_modes=nm,
                          energy_range=er, scoring=sc,
                          min_rmsd=DEFAULTS["min_rmsd"])
            base = {
                "study":         "grid_search",
                "combo_label":   label,
                "box_size":      bs,
                "exhaustiveness": exh,
                "num_modes":     nm,
                "energy_range":  er,
                "scoring":       sc,
                "compound_id":   cid,
                "smiles":        smiles,
                **calc_properties(smiles),
                **vr,
            }
            record(base)

            if vr.get("error") is None:
                compound_scores.append(vr["best_score"])
                print(f"    {cid}: {vr['best_score']:.2f}  ({vr['runtime_s']:.1f}s)")

        if compound_scores:
            grid_rows.append({
                "combo_label":     label,
                "box_size":        bs,
                "exhaustiveness":  exh,
                "num_modes":       nm,
                "energy_range":    er,
                "scoring":         sc,
                "mean_best_score": round(np.mean(compound_scores), 3),
                "std_best_score":  round(np.std(compound_scores), 3),
                "min_best_score":  round(np.min(compound_scores), 3),
            })

    grid_df = pd.DataFrame(grid_rows)
    if not grid_df.empty:
        grid_df = grid_df.sort_values("mean_best_score")
    out_csv = Path(OPTIMIZATION_DIR) / "grid_search_results.csv"
    grid_df.to_csv(out_csv, index=False)
    print(f"\n  Saved: {out_csv}")
    return grid_df


# ===========================================================================
#  STUDY 3 — REPRODUCIBILITY
# ===========================================================================

def run_reproducibility(compounds, n_repeats=N_REPRODUCIBILITY_REPEATS):
    print(f"\n{'='*60}")
    print(f"  REPRODUCIBILITY  ({n_repeats} repeats of best config)")
    print(f"{'='*60}")
    cfg = REPRODUCIBILITY_CONFIG

    repro_rows = []
    for rep in range(1, n_repeats + 1):
        print(f"\n  Repeat {rep}/{n_repeats}")
        for _, row in compounds.iterrows():
            smiles = str(row[SMILES_COL]).strip()
            cid    = row["_id"]
            run_id = f"repro_{cid}_rep{rep}"

            pdbqt, err = smiles_to_pdbqt(smiles, cid)
            if err:
                continue

            vr = run_vina(pdbqt, run_id,
                          box_x=cfg["box_size_x"], box_y=cfg["box_size_y"],
                          box_z=cfg["box_size_z"],
                          exhaustiveness=cfg["exhaustiveness"],
                          num_modes=cfg["num_modes"],
                          energy_range=cfg["energy_range"],
                          scoring=cfg["scoring"],
                          min_rmsd=cfg["min_rmsd"])
            base = {
                "study":      "reproducibility",
                "repeat":     rep,
                "compound_id": cid,
                "smiles":     smiles,
                **cfg,
                **calc_properties(smiles),
                **vr,
            }
            record(base)

            if vr.get("error") is None:
                repro_rows.append({
                    "repeat":       rep,
                    "compound_id":  cid,
                    "best_score":   vr["best_score"],
                    "runtime_s":    vr["runtime_s"],
                })
                print(f"    {cid} rep{rep}: {vr['best_score']:.2f} kcal/mol")

    repro_df = pd.DataFrame(repro_rows)
    if not repro_df.empty:
        stats_df = (
            repro_df.groupby("compound_id")["best_score"]
            .agg(["mean", "std", "min", "max"])
            .round(3)
            .reset_index()
        )
        stats_df.columns = ["compound_id", "mean_score", "std_score",
                             "min_score", "max_score"]
        print("\n  Reproducibility statistics:")
        print(stats_df.to_string(index=False))

    out_csv = Path(OPTIMIZATION_DIR) / "reproducibility_results.csv"
    repro_df.to_csv(out_csv, index=False)
    print(f"\n  Saved: {out_csv}")
    return repro_df


# ===========================================================================
#  PLOTS
# ===========================================================================

def _save_fig(name):
    path = Path(OPTIMIZATION_DIR, "figures", f"{name}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {path}")


def plot_sweep(df, param_name, xlabel, title):
    if df.empty or not PLOTTING:
        return

    df = df.copy()
    # attempt numeric sort
    try:
        df["_sort"] = df["param_value"].astype(float)
        df = df.sort_values("_sort")
    except (ValueError, TypeError):
        pass

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    xs = df["param_value"].astype(str)

    # left: mean ± std bar chart
    ax = axes[0]
    bars = ax.bar(xs, df["mean_best_score"], color="steelblue",
                  alpha=0.85, edgecolor="k", linewidth=0.6)
    ax.errorbar(xs, df["mean_best_score"], yerr=df["std_best_score"],
                fmt="none", color="black", capsize=4, linewidth=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Best Docking Score (kcal/mol)")
    ax.set_title("Mean ± SD across reference compounds")
    ax.tick_params(axis="x", rotation=45)

    # annotate best bar
    best_idx = df["mean_best_score"].idxmin()
    best_bar = bars[list(df.index).index(best_idx)]
    best_bar.set_color("darkorange")
    ax.annotate("best", xy=(best_bar.get_x() + best_bar.get_width() / 2,
                             df.loc[best_idx, "mean_best_score"]),
                xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=8, color="darkorange")

    # right: best individual score
    ax2 = axes[1]
    ax2.bar(xs, df["min_best_score"], color="teal", alpha=0.85,
            edgecolor="k", linewidth=0.6)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Best Individual Score (kcal/mol)")
    ax2.set_title("Best score across reference compounds")
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    _save_fig(f"sweep_{param_name}")


def plot_scoring_comparison(df_all, compounds):
    """
    Bar chart + strip plot comparing vina vs vinardo
    per compound for the default box/exhaustiveness.
    """
    if not PLOTTING:
        return
    sub = df_all[
        (df_all["study"] == "sweep_scoring")
        & (df_all["error"].isna())
    ][["param_value", "compound_id", "best_score"]].copy()

    if sub.empty:
        return

    pivot = sub.pivot_table(index="compound_id", columns="param_value",
                            values="best_score", aggfunc="min")

    fig, ax = plt.subplots(figsize=(8, 5))
    x      = np.arange(len(pivot))
    width  = 0.35
    cols   = list(pivot.columns)
    colors = ["steelblue", "darkorange", "seagreen"]

    for j, col in enumerate(cols):
        offset = (j - len(cols) / 2 + 0.5) * width
        ax.bar(x + offset, pivot[col], width, label=col,
               color=colors[j % len(colors)], alpha=0.85, edgecolor="k")

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=45, ha="right")
    ax.set_ylabel("Best Docking Score (kcal/mol)")
    ax.set_title("Scoring Function Comparison per Compound")
    ax.legend(title="Scoring function")
    ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")
    plt.tight_layout()
    _save_fig("sweep_scoring_comparison")


def plot_asymmetric_boxes(sweep_df):
    if sweep_df.empty or not PLOTTING:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    xs = sweep_df["param_value"].astype(str)
    bars = ax.bar(xs, sweep_df["mean_best_score"],
                  color="mediumpurple", alpha=0.85, edgecolor="k")
    ax.errorbar(xs, sweep_df["mean_best_score"], yerr=sweep_df["std_best_score"],
                fmt="none", color="black", capsize=4)
    best_idx = sweep_df["mean_best_score"].idxmin()
    bars[list(sweep_df.index).index(best_idx)].set_color("darkorange")
    ax.set_xlabel("Box dimensions (X × Y × Z, Å)")
    ax.set_ylabel("Mean Best Docking Score (kcal/mol)")
    ax.set_title("Asymmetric Box Size Optimization")
    ax.tick_params(axis="x", rotation=60)
    plt.tight_layout()
    _save_fig("sweep_asymmetric_boxes")


def plot_grid_heatmap(grid_df):
    if grid_df.empty or not PLOTTING:
        return
    # heatmap: exhaustiveness × box_size, colour = mean score
    try:
        pivot = grid_df.pivot_table(
            index="exhaustiveness", columns="box_size",
            values="mean_best_score", aggfunc="min"
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn_r",
                    linewidths=0.4, ax=ax,
                    cbar_kws={"label": "Mean Best Score (kcal/mol)"})
        ax.set_title("Grid Search: Box Size × Exhaustiveness\n(min over other params)")
        ax.set_xlabel("Box Size (Å)")
        ax.set_ylabel("Exhaustiveness")
        plt.tight_layout()
        _save_fig("grid_heatmap_box_vs_exhaustiveness")
    except Exception as e:
        print(f"  Heatmap skipped: {e}")


def plot_grid_top_configs(grid_df, top_n=10):
    if grid_df.empty or not PLOTTING:
        return
    top = grid_df.nsmallest(top_n, "mean_best_score")
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(top["combo_label"][::-1], top["mean_best_score"][::-1],
                   color="steelblue", alpha=0.85, edgecolor="k")
    ax.errorbar(top["mean_best_score"][::-1],
                np.arange(len(top)),
                xerr=top["std_best_score"][::-1],
                fmt="none", color="black", capsize=4)
    ax.set_xlabel("Mean Best Score (kcal/mol)")
    ax.set_title(f"Top {top_n} Grid-Search Configurations")
    bars[0].set_color("darkorange")
    plt.tight_layout()
    _save_fig("grid_top_configs")


def plot_reproducibility(repro_df):
    if repro_df.empty or not PLOTTING:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Reproducibility: Score Variance Across Repeats", fontsize=12)

    # left: box plot per compound
    ax = axes[0]
    groups  = [g["best_score"].values for _, g in repro_df.groupby("compound_id")]
    labels  = list(repro_df["compound_id"].unique())
    bp = ax.boxplot(groups, patch_artist=True,
                    boxprops=dict(facecolor="lightsteelblue", color="navy"),
                    medianprops=dict(color="darkorange", linewidth=2))
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Best Score (kcal/mol)")
    ax.set_title("Score distribution per compound")

    # right: CV bar chart
    ax2 = axes[1]
    stats = (repro_df.groupby("compound_id")["best_score"]
             .agg(["mean", "std"]).reset_index())
    stats["cv_pct"] = (stats["std"] / stats["mean"].abs() * 100).round(2)
    ax2.bar(stats["compound_id"], stats["cv_pct"],
            color="steelblue", alpha=0.85, edgecolor="k")
    ax2.set_ylabel("Coefficient of Variation (%)")
    ax2.set_title("Score reproducibility (CV %)")
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    _save_fig("reproducibility")


def plot_parameter_importance(df_all):
    """
    Summary: for each sweep, show the range (max−min of mean score).
    Larger range → parameter has more impact.
    """
    if not PLOTTING:
        return
    rows = []
    for study in df_all["study"].dropna().unique():
        sub = df_all[(df_all["study"] == study) & (df_all["error"].isna())]
        if sub.empty or "best_score" not in sub.columns:
            continue
        grouped = sub.groupby("param_value")["best_score"].mean()
        if len(grouped) < 2:
            continue
        impact = grouped.max() - grouped.min()
        rows.append({"parameter": study.replace("sweep_", ""), "impact": round(impact, 3)})

    if not rows:
        return
    imp_df = pd.DataFrame(rows).sort_values("impact", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(imp_df["parameter"], imp_df["impact"],
                  color="steelblue", alpha=0.85, edgecolor="k")
    bars[0].set_color("darkorange")
    ax.set_ylabel("Score Range (kcal/mol)  — larger = more sensitive")
    ax.set_title("Parameter Sensitivity  (range of mean best score across sweep values)")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    _save_fig("parameter_importance")


# ===========================================================================
#  REPORT
# ===========================================================================

def generate_report(compounds):
    """
    Write a human-readable Markdown summary of every sweep
    (used directly in thesis Methods / Results section).
    """
    lines = [
        "# PDE10A Docking Parameter Optimization Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Study Design",
        f"- Reference compounds : {len(compounds)} top ML hits",
        f"- Protein             : 7QPF (PDE10A)",
        f"- Docking software    : AutoDock Vina ≥ 1.2",
        f"- Box centre          : X={CENTER_X}, Y={CENTER_Y}, Z={CENTER_Z} Å",
        "",
        "## Default Parameters",
        "| Parameter | Default Value |",
        "|-----------|--------------|",
    ]
    for k, v in DEFAULTS.items():
        lines.append(f"| {k} | {v} |")

    lines += ["", "## Sweep Results", ""]

    master_df = pd.DataFrame(master_rows)

    sweep_names = {
        "sweep_box_size":        ("Box Size (Å)",           SWEEP_BOX_SIZES),
        "sweep_exhaustiveness":  ("Exhaustiveness",          SWEEP_EXHAUSTIVENESS),
        "sweep_num_modes":       ("Number of Modes",         SWEEP_NUM_MODES),
        "sweep_energy_range":    ("Energy Range (kcal/mol)", SWEEP_ENERGY_RANGE),
        "sweep_scoring":         ("Scoring Function",        SWEEP_SCORING),
        "sweep_min_rmsd":        ("Min RMSD (Å)",            SWEEP_MIN_RMSD),
        "sweep_asymmetric_boxes":("Asymmetric Box Dims",     []),
    }

    for study, (label, _) in sweep_names.items():
        sub = master_df[
            (master_df["study"] == study) & (master_df["error"].isna())
        ] if "study" in master_df.columns else pd.DataFrame()
        if sub.empty:
            continue
        summ = sub.groupby("param_value")["best_score"].agg(["mean", "std", "min"]).round(3)
        lines += [
            f"### {label}",
            "",
            "| Value | Mean Score | Std | Best Score |",
            "|-------|-----------|-----|------------|",
        ]
        for pv, r in summ.iterrows():
            lines.append(f"| {pv} | {r['mean']:.3f} | {r['std']:.3f} | {r['min']:.3f} |")
        best_val = summ["mean"].idxmin()
        lines += ["", f"**Recommended value: {best_val}**", ""]

    report_path = Path(OPTIMIZATION_DIR) / "optimization_report.md"
    report_path.write_text("\n".join(lines))
    print(f"\n  Report saved: {report_path}")


# ===========================================================================
#  MAIN
# ===========================================================================

def main():
    print("=" * 60)
    print("  PDE10A Docking Parameter Optimization Study")
    print("=" * 60)
    print(f"  Output directory : {OPTIMIZATION_DIR}")
    print(f"  Reference cpds   : {N_REFERENCE_COMPOUNDS}")
    print(f"  Protein          : {PROTEIN_PDBQT}")
    print(f"  Vina             : {VINA_PATH}")

    if not os.path.exists(PROTEIN_PDBQT):
        print(f"\nERROR: Protein not found: {PROTEIN_PDBQT}")
        sys.exit(1)

    setup_dirs()
    compounds = load_reference_compounds(N_REFERENCE_COMPOUNDS)
    print(f"\n  Reference compounds loaded:")
    for _, r in compounds.iterrows():
        s = str(r[SMILES_COL])[:50]
        p = r.get("Prediction_Probability", "N/A")
        print(f"    {r['_id']}  prob={p}  {s}")

    # -----------------------------------------------------------------------
    #  STUDY 1a: Cubic box size
    # -----------------------------------------------------------------------
    df_box = run_sweep(
        "sweep_box_size", "box_size", SWEEP_BOX_SIZES, compounds,
        override_fn=lambda v: {"box_x": v, "box_y": v, "box_z": v},
        extra_label_fn=lambda v: str(v),
    )
    plot_sweep(df_box, "box_size", "Cubic Box Size (Å)",
               "Effect of Cubic Box Size on Docking Score")

    # -----------------------------------------------------------------------
    #  STUDY 1b: Asymmetric boxes
    # -----------------------------------------------------------------------
    df_asym = run_sweep(
        "sweep_asymmetric_boxes", "box_dims", SWEEP_ASYMMETRIC_BOXES, compounds,
        override_fn=lambda v: {"box_x": v[0], "box_y": v[1], "box_z": v[2]},
        extra_label_fn=lambda v: f"{v[0]}x{v[1]}x{v[2]}",
    )
    plot_asymmetric_boxes(df_asym)

    # -----------------------------------------------------------------------
    #  STUDY 1c: Exhaustiveness
    # -----------------------------------------------------------------------
    df_exh = run_sweep(
        "sweep_exhaustiveness", "exhaustiveness", SWEEP_EXHAUSTIVENESS, compounds,
    )
    plot_sweep(df_exh, "exhaustiveness", "Exhaustiveness",
               "Effect of Exhaustiveness on Docking Score")

    # -----------------------------------------------------------------------
    #  STUDY 1d: Number of modes
    # -----------------------------------------------------------------------
    df_nm = run_sweep(
        "sweep_num_modes", "num_modes", SWEEP_NUM_MODES, compounds,
    )
    plot_sweep(df_nm, "num_modes", "Number of Output Modes",
               "Effect of Number of Modes on Docking Score")

    # -----------------------------------------------------------------------
    #  STUDY 1e: Energy range
    # -----------------------------------------------------------------------
    df_er = run_sweep(
        "sweep_energy_range", "energy_range", SWEEP_ENERGY_RANGE, compounds,
    )
    plot_sweep(df_er, "energy_range", "Energy Range (kcal/mol)",
               "Effect of Energy Range on Docking Score")

    # -----------------------------------------------------------------------
    #  STUDY 1f: Scoring function
    # -----------------------------------------------------------------------
    df_sc = run_sweep(
        "sweep_scoring", "scoring", SWEEP_SCORING, compounds,
    )
    plot_sweep(df_sc, "scoring", "Scoring Function",
               "Comparison of Scoring Functions")

    # -----------------------------------------------------------------------
    #  STUDY 1g: Min RMSD
    # -----------------------------------------------------------------------
    df_mr = run_sweep(
        "sweep_min_rmsd", "min_rmsd", SWEEP_MIN_RMSD, compounds,
    )
    plot_sweep(df_mr, "min_rmsd", "Min RMSD (Å)",
               "Effect of Pose-Clustering RMSD Threshold")

    # -----------------------------------------------------------------------
    #  STUDY 2: Grid search
    # -----------------------------------------------------------------------
    grid_df = run_grid_search(compounds)
    plot_grid_heatmap(grid_df)
    plot_grid_top_configs(grid_df)

    # -----------------------------------------------------------------------
    #  STUDY 3: Reproducibility
    # -----------------------------------------------------------------------
    repro_df = run_reproducibility(compounds)
    plot_reproducibility(repro_df)

    # -----------------------------------------------------------------------
    #  Cross-study plots
    # -----------------------------------------------------------------------
    master_df = pd.DataFrame(master_rows)
    plot_scoring_comparison(master_df, compounds)
    plot_parameter_importance(master_df)

    # -----------------------------------------------------------------------
    #  Save everything
    # -----------------------------------------------------------------------
    master_path = save_master()
    generate_report(compounds)

    print("\n" + "=" * 60)
    print("  OPTIMIZATION STUDY COMPLETE")
    print("=" * 60)
    print(f"  Total Vina runs   : {len(master_rows)}")
    print(f"  Master CSV        : {master_path}")
    print(f"  Figures           : {OPTIMIZATION_DIR}/figures/")
    print(f"  Report            : {OPTIMIZATION_DIR}/optimization_report.md")

    # Final recommendation
    if not master_df.empty and "best_score" in master_df.columns:
        ok = master_df[master_df["error"].isna()]
        if not ok.empty:
            best_row = ok.loc[ok["best_score"].idxmin()]
            print(f"\n  Best individual result across ALL runs:")
            print(f"    Compound  : {best_row.get('compound_id', 'N/A')}")
            print(f"    Score     : {best_row['best_score']:.2f} kcal/mol")
            print(f"    Study     : {best_row.get('study', 'N/A')}")
            print(f"    Box       : {best_row.get('param_box_x', '?')}×"
                  f"{best_row.get('param_box_y', '?')}×"
                  f"{best_row.get('param_box_z', '?')} Å")
            print(f"    Exh.      : {best_row.get('param_exhaustiveness', '?')}")
            print(f"    Scoring   : {best_row.get('param_scoring', '?')}")

    print("\n  Tip: update REPRODUCIBILITY_CONFIG with the best parameters,")
    print("  then re-run Study 3 to confirm stability.")
    print("=" * 60)


if __name__ == "__main__":
    main()
