import os
import sys
import subprocess
import pandas as pd
from pathlib import Path

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcTPSA
except ImportError:
    print("ERROR: RDKit not found. Install with: pip3 install rdkit")
    sys.exit(1)

from utils import BASE_DIR, standardize_mol

# ============================================================
#  CONFIG — edit these values before running
# ============================================================

CSV_FILE      = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")  # model-selected hits
TOP_N         = 100       # dock only the top N by prediction probability
SMILES_COL    = "smiles"
ID_COL        = None

PROTEIN_PDBQT = str(BASE_DIR / "7QPF_ready.pdbqt")

# Box center — from ChimeraX "measure center :EFJ"
CENTER_X =  -4.08
CENTER_Y = -26.09
CENTER_Z =  37.54

BOX_SIZE       = 24       # optimal: from docking_optimization_study
EXHAUSTIVENESS = 24
NUM_MODES      = 9
ENERGY_RANGE   = 1

OUTPUT_DIR = str(BASE_DIR / "docking_results_final")
VINA_PATH  = "vina"

# ============================================================
#  SETUP
# ============================================================

def setup_directories():
    dirs = [OUTPUT_DIR,
            f"{OUTPUT_DIR}/ligands_pdb",
            f"{OUTPUT_DIR}/ligands_pdbqt",
            f"{OUTPUT_DIR}/poses"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print(f"[+] Output directories ready in: {OUTPUT_DIR}/")

# ============================================================
#  STEP 1 — Load and validate CSV
# ============================================================

def load_csv(csv_file, smiles_col, id_col):
    print(f"\n[1] Loading CSV: {csv_file}")

    if not os.path.exists(csv_file):
        print(f"ERROR: CSV file not found: {csv_file}")
        sys.exit(1)

    df = pd.read_csv(csv_file)
    print(f"    Found {len(df)} rows, columns: {list(df.columns)}")

    if smiles_col not in df.columns:
        print(f"ERROR: Column '{smiles_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)

    if 'Prediction_Probability' in df.columns:
        df = df.sort_values('Prediction_Probability', ascending=False)
    df = df.head(TOP_N).reset_index(drop=True)
    print(f"    Selected top {len(df)} molecules for docking.")

    if id_col and id_col in df.columns:
        df["_id"] = df[id_col].astype(str)
    else:
        df["_id"] = [f"compound_{i+1:03d}" for i in range(len(df))]

    return df

# ============================================================
#  STEP 2 — Convert SMILES to 3D PDB
# ============================================================

def smiles_to_3d_pdb(smiles, compound_id, output_dir):
    pdb_path = f"{output_dir}/ligands_pdb/{compound_id}.pdb"
    mol = standardize_mol(smiles)
    if mol is None:
        return None, "Invalid or unstandardizable SMILES"

    mol = Chem.AddHs(mol)

    result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    if result == -1:
        result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if result == -1:
            return None, "Could not generate 3D coordinates"

    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    Chem.MolToPDBFile(mol, pdb_path)
    return pdb_path, None

# ============================================================
#  STEP 3 — Convert PDB to PDBQT using OpenBabel
# ============================================================

def pdb_to_pdbqt(pdb_path, compound_id, output_dir):
    pdbqt_path = f"{output_dir}/ligands_pdbqt/{compound_id}.pdbqt"

    cmd = ["obabel", pdb_path, "-O", pdbqt_path,
           "--partialcharge", "gasteiger", "-h"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if not os.path.exists(pdbqt_path) or os.path.getsize(pdbqt_path) == 0:
        return None, f"OpenBabel failed: {result.stderr.strip()}"

    return pdbqt_path, None

# ============================================================
#  STEP 4 — Run AutoDock Vina
# ============================================================

def run_vina(ligand_pdbqt, compound_id, protein_pdbqt, output_dir,
             center_x, center_y, center_z, box_size,
             exhaustiveness, num_modes, energy_range):

    out_path = f"{output_dir}/poses/{compound_id}_docked.pdbqt"
    log_path = f"{output_dir}/poses/{compound_id}_log.txt"

    cmd = [
        VINA_PATH,
        "--receptor", protein_pdbqt,
        "--ligand",   ligand_pdbqt,
        "--center_x", str(center_x),
        "--center_y", str(center_y),
        "--center_z", str(center_z),
        "--size_x",   str(box_size),
        "--size_y",   str(box_size),
        "--size_z",   str(box_size),
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes",      str(num_modes),
        "--energy_range",   str(energy_range),
        "--out", out_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    with open(log_path, "w") as f:
        f.write(result.stdout)
        if result.stderr:
            f.write("\nSTDERR:\n" + result.stderr)

    best_score = None
    for line in result.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "1":
            try:
                best_score = float(parts[1])
                break
            except ValueError:
                pass

    if result.returncode != 0 and best_score is None:
        return None, None, result.stderr.strip()

    return out_path, best_score, None

# ============================================================
#  STEP 5 — Calculate molecular properties
# ============================================================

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
    except Exception as e:
        print(f"Warning: calc_properties failed for '{smiles[:40]}': {e}")
        return {}

# ============================================================
#  POST-DOCKING: Prioritized Hit List
# ============================================================

def build_prioritized_hit_list(results_df, ml_probs_csv, output_dir):
    if results_df.empty:
        print("No docking results to prioritize.")
        return results_df

    try:
        df_ml = pd.read_csv(ml_probs_csv)
        df_ml['smiles_key']       = df_ml['smiles'].astype(str).str.strip()
        results_df['smiles_key']  = results_df['smiles'].astype(str).str.strip()

        merged = results_df.merge(
            df_ml[['smiles_key', 'Prediction_Probability']],
            on='smiles_key', how='left'
        )

        merged['Prediction_Probability'] = merged['Prediction_Probability'].fillna(0.75)

        min_score = merged['vina_score'].min()
        if min_score == 0:
            print("Warning: min vina score is 0 — skipping normalization.")
            merged['normalized_vina'] = 1.0
        else:
            merged['normalized_vina'] = merged['vina_score'] / min_score

        merged['combined_score'] = (
            merged['Prediction_Probability'] * 0.4
            + merged['normalized_vina'] * 0.6
        )

        merged = merged.sort_values('combined_score', ascending=False).reset_index(drop=True)
        merged['final_rank'] = merged.index + 1
        merged = merged.drop(columns=['smiles_key'])

        out_csv = f"{output_dir}/prioritized_hit_list.csv"
        merged.to_csv(out_csv, index=False)
        print(f"\n[6] Prioritized hit list saved to: {out_csv}")
        print("    Top 5 by combined score:")
        print(merged[['final_rank', 'compound_id', 'vina_score',
                       'Prediction_Probability', 'combined_score']].head(5).to_string(index=False))

        return merged

    except Exception as e:
        print(f"Warning: prioritization step failed: {e}")
        return results_df

# ============================================================
#  MAIN PIPELINE
# ============================================================

def main():
    print("=" * 60)
    print("  PDE10A Inhibitor Docking Pipeline")
    print("=" * 60)

    if CENTER_X == 0.0 and CENTER_Y == 0.0 and CENTER_Z == 0.0:
        print("\nWARNING: Box center is still 0,0,0 — did you edit the CONFIG?")
        ans = input("Continue anyway? (yes/no): ").strip().lower()
        if ans != "yes":
            sys.exit(0)

    if not os.path.exists(PROTEIN_PDBQT):
        print(f"\nERROR: Protein file not found: {PROTEIN_PDBQT}")
        sys.exit(1)

    setup_directories()
    df = load_csv(CSV_FILE, SMILES_COL, ID_COL)

    results = []
    failed  = []
    total   = len(df)
    print(f"\n[2-4] Processing {total} compounds...\n")

    for i, row in df.iterrows():
        smiles      = str(row[SMILES_COL]).strip()
        compound_id = str(row["_id"]).strip().replace(" ", "_")
        num         = i + 1

        print(f"  [{num:3d}/{total}] {compound_id}", end=" ... ", flush=True)

        if not smiles or smiles.lower() in ("nan", "none", ""):
            print("SKIP (empty SMILES)")
            failed.append({"compound_id": compound_id, "smiles": smiles, "error": "empty SMILES"})
            continue

        pdb_path, err = smiles_to_3d_pdb(smiles, compound_id, OUTPUT_DIR)
        if err:
            print(f"FAIL (3D gen: {err})")
            failed.append({"compound_id": compound_id, "smiles": smiles, "error": err})
            continue

        pdbqt_path, err = pdb_to_pdbqt(pdb_path, compound_id, OUTPUT_DIR)
        if err:
            print(f"FAIL (PDBQT: {err})")
            failed.append({"compound_id": compound_id, "smiles": smiles, "error": err})
            continue

        out_path, score, err = run_vina(
            pdbqt_path, compound_id, PROTEIN_PDBQT, OUTPUT_DIR,
            CENTER_X, CENTER_Y, CENTER_Z, BOX_SIZE,
            EXHAUSTIVENESS, NUM_MODES, ENERGY_RANGE
        )
        if err:
            print(f"FAIL (Vina: {err[:60]})")
            failed.append({"compound_id": compound_id, "smiles": smiles, "error": err})
            continue

        props = calc_properties(smiles)

        results.append({
            "rank":        None,
            "compound_id": compound_id,
            "smiles":      smiles,
            "vina_score":  score,
            "pose_file":   out_path,
            **props
        })

        print(f"OK  ({score:.2f} kcal/mol)" if score else "OK  (no score)")

    print(f"\n[5] Saving results...")

    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values("vina_score").reset_index(drop=True)
        results_df["rank"] = results_df.index + 1

        out_csv = f"{OUTPUT_DIR}/docking_results.csv"
        results_df.to_csv(out_csv, index=False)
        print(f"    Results saved to: {out_csv}")

    if failed:
        fail_df = pd.DataFrame(failed)
        fail_df.to_csv(f"{OUTPUT_DIR}/failed_compounds.csv", index=False)
        print(f"    Failed compounds: {OUTPUT_DIR}/failed_compounds.csv  ({len(failed)} compounds)")

    build_prioritized_hit_list(results_df, CSV_FILE, OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  DOCKING COMPLETE")
    print("=" * 60)
    print(f"  Total compounds     : {total}")
    print(f"  Successfully docked : {len(results)}")
    print(f"  Failed              : {len(failed)}")

    if not results_df.empty:
        top10 = results_df.head(10)
        print(f"\n  TOP 10 COMPOUNDS BY DOCKING SCORE:")
        print(f"  {'Rank':<5} {'ID':<25} {'Score (kcal/mol)':<18} {'MW':<8} {'LogP'}")
        print(f"  {'-'*65}")
        for _, r in top10.iterrows():
            score_val = f"{r['vina_score']:.2f}" if pd.notna(r['vina_score']) else "N/A"
            print(f"  {int(r['rank']):<5} {str(r['compound_id']):<25} {score_val:<18} "
                  f"{r.get('MW','N/A'):<8} {r.get('LogP','N/A')}")

        best = results_df.iloc[0]
        print(f"\n  BEST COMPOUND: {best['compound_id']}")
        print(f"  Score: {best['vina_score']:.2f} kcal/mol")
        print(f"  Visualize: open {best['pose_file']} in ChimeraX")

    print(f"\n  All poses     : {OUTPUT_DIR}/poses/")
    print(f"  Docking CSV   : {OUTPUT_DIR}/docking_results.csv")
    print(f"  Priority list : {OUTPUT_DIR}/prioritized_hit_list.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
