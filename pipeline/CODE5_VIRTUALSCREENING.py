import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from rdkit import DataStructs
import joblib
import gc
from joblib import Parallel, delayed
from functools import lru_cache

from utils import (
    BASE_DIR, standardize_mol,
    get_explicit_fp_from_mol, get_extended_features_from_mol, passes_lipinski_mol,
    get_explicit_fp,
    AD_TANIMOTO_THRESHOLD, VS_PROBABILITY_THRESHOLD,
    SMILES_COL_BIGDATA, PIC50_ACTIVE_THRESHOLD, PIC50_INACTIVE_THRESHOLD,
    apply_academic_style, C_HITS, C_KNOWN, C_LINE, C_DECOY
)

base_dir      = str(BASE_DIR) + "/"
input_bigdata = str(BASE_DIR / "bigdata.csv")
model_path    = str(BASE_DIR / "Final_Jury_Model.pkl")
smiles_col    = SMILES_COL_BIGDATA

N_FEATURES  = 4269
chunk_size  = 5000
N_JOBS      = 2
BATCH_SIZE  = 500

#%%
# ==========================================
# STEP 1: Load the Model
# ==========================================
print("Loading the trained Jury Model...")
jury_model = joblib.load(model_path)
print(f"Model loaded. Expects {jury_model.n_features_in_} features.")

#%%
# ==========================================
# STEP 2: Load Training Set for AD Check
# ==========================================
print("Loading training set for applicability domain check...")
df_train = pd.read_csv(str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv"))
df_train = df_train[
    (df_train['pIC50'] >= PIC50_ACTIVE_THRESHOLD) |
    (df_train['pIC50'] <= PIC50_INACTIVE_THRESHOLD)
].reset_index(drop=True)

fps_train_ad = [
    fp for fp in (get_explicit_fp(s) for s in df_train['canonical_smiles'])
    if fp is not None
]
print(f"AD reference set: {len(fps_train_ad)} training fingerprints loaded.")

def process_molecule(smiles):
    mol = standardize_mol(smiles)
    if mol is None:
        return None, None, None
    ecfp_fp  = get_explicit_fp_from_mol(mol)
    features = get_extended_features_from_mol(mol)
    return mol, ecfp_fp, features

#%%
# ==========================================
# STEP 3: Optimized Chunked Virtual Screening
# ==========================================
apply_academic_style()

all_probabilities = []
active_candidates = []
total_molecules   = 0
total_processed   = 0
total_ro5_passed  = 0
total_ad_passed   = 0

print(f"\nStarting OPTIMIZED virtual screening (batch size: {chunk_size}, N_JOBS: {N_JOBS})...")
print(f"Filters: Lipinski Ro5 → AD Tanimoto >= {AD_TANIMOTO_THRESHOLD} → ML prob >= {VS_PROBABILITY_THRESHOLD}\n")

for chunk_num, chunk in enumerate(pd.read_csv(input_bigdata, chunksize=chunk_size)):
    chunk = chunk.dropna(subset=[smiles_col]).reset_index(drop=True)
    if len(chunk) == 0:
        continue

    original_size   = len(chunk)
    total_molecules += original_size

    results = Parallel(n_jobs=N_JOBS, batch_size=BATCH_SIZE)(
        delayed(process_molecule)(s) for s in chunk[smiles_col]
    )
    mols, ecfp_fps, feat_arrays = zip(*results) if results else ([], [], [])

    ro5_mask = np.array([
        passes_lipinski_mol(m) if m is not None else False
        for m in mols
    ])
    n_ro5 = int(ro5_mask.sum())
    total_ro5_passed += n_ro5

    if n_ro5 == 0:
        continue

    ad_mask = np.zeros(len(chunk), dtype=bool)
    for i, (fp, keep) in enumerate(zip(ecfp_fps, ro5_mask)):
        if keep and fp is not None and len(fps_train_ad) > 0:
            try:
                max_sim = float(max(DataStructs.BulkTanimotoSimilarity(fp, fps_train_ad)))
                ad_mask[i] = max_sim >= AD_TANIMOTO_THRESHOLD
            except Exception as e:
                pass
    n_ad = int(ad_mask.sum())
    total_ad_passed += n_ad

    if n_ad == 0:
        continue

    valid_rows   = []
    valid_feats  = []
    for i, (keep, feats) in enumerate(zip(ad_mask, feat_arrays)):
        if keep and feats is not None and not np.any(np.isnan(feats)):
            valid_rows.append(i)
            valid_feats.append(feats)

    if len(valid_rows) == 0:
        continue

    X_chunk     = pd.DataFrame(valid_feats, columns=[f'feat_{i}' for i in range(N_FEATURES)])
    valid_chunk = chunk.iloc[valid_rows].reset_index(drop=True).copy()

    probs = jury_model.predict_proba(X_chunk)[:, 1]
    all_probabilities.extend(probs)

    valid_chunk['Prediction_Probability'] = probs
    valid_chunk['Predicted_Class']        = (probs >= VS_PROBABILITY_THRESHOLD).astype(int)

    actives_in_chunk = valid_chunk[valid_chunk['Predicted_Class'] == 1]
    if len(actives_in_chunk) > 0:
        active_candidates.append(actives_in_chunk)

    total_processed += len(valid_chunk)

    print(
        f"Batch {chunk_num+1:3d} | screened: {total_processed:>8,} | "
        f"Ro5: {n_ro5:>5} | AD: {n_ad:>5} | "
        f"hits: {len(actives_in_chunk):>4} | "
        f"[{original_size} → {n_ro5} → {n_ad} → {len(valid_chunk)}]"
    )

    del X_chunk, valid_feats, valid_chunk, results, mols, ecfp_fps, feat_arrays
    gc.collect()

print(f"\nScreening complete!")
print(f"  Total screened    : {total_processed:,}")
print(f"  Passed Ro5        : {total_ro5_passed:,}")
print(f"  Passed AD check   : {total_ad_passed:,}")

#%%
# ==========================================
# STEP 4: Visualizations
# ==========================================
print("Generating presentation graphs...")

total_actives = sum(len(d) for d in active_candidates) if active_candidates else 0

fig, ax = plt.subplots(figsize=(5.0, 3.2))

ax.hist(all_probabilities, bins=50, color=C_HITS, alpha=0.82, linewidth=0)
ax.axvline(VS_PROBABILITY_THRESHOLD, color=C_KNOWN, linewidth=1.1, linestyle='--',
           label=f'Decision threshold ({VS_PROBABILITY_THRESHOLD:.0%})')

ax.set_xlabel('Predicted probability of activity')
ax.set_ylabel('Number of molecules')
ax.set_title(f'Prediction score distribution  (n = {total_processed:,} scored)')
ax.legend(handlelength=1.5)
ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))

plt.tight_layout()
plt.savefig(f"{base_dir}09_Virtual_Screening_Probability.png")
plt.show()

funnel_labels = [
    f'Total molecules screened',
    f'Lipinski Ro5 filter',
    f'Applicability domain\n(Tanimoto ≥ {AD_TANIMOTO_THRESHOLD})',
    f'Predicted active\n(ML score ≥ {VS_PROBABILITY_THRESHOLD:.0%})',
]
funnel_counts  = [total_molecules, total_ro5_passed, total_ad_passed, total_actives]
funnel_colors  = ['#CCCCCC', '#AAAAAA', '#888888', C_HITS]

fig, ax = plt.subplots(figsize=(5.5, 3.5))
y_pos = np.arange(len(funnel_labels))
bars  = ax.barh(y_pos[::-1], funnel_counts, color=funnel_colors, height=0.55, linewidth=0)

for bar, count in zip(bars, funnel_counts):
    pct = f'  {count / max(funnel_counts[0], 1) * 100:.2f}%' if funnel_counts[0] > 0 else ''
    ax.text(bar.get_width() + max(funnel_counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{count:,}{pct}', va='center', fontsize=8)

ax.set_yticks(y_pos[::-1])
ax.set_yticklabels(funnel_labels, fontsize=8.5)
ax.set_xlabel('Number of compounds')
ax.set_title('Virtual screening funnel')
ax.set_xlim(0, max(funnel_counts) * 1.30)
ax.xaxis.set_major_locator(ticker.MaxNLocator(5))

plt.tight_layout()
plt.savefig(f"{base_dir}10_Virtual_Screening_HitRate.png")
plt.show()

#%%
# ==========================================
# STEP 5: Save Active Candidates
# ==========================================
print("\nSaving final candidate list...")

if total_actives > 0:
    final_actives_df = pd.concat(active_candidates, ignore_index=True)
    final_actives_df = final_actives_df.sort_values(
        by='Prediction_Probability', ascending=False
    )
    output_actives_csv = f"{base_dir}PDE10A_Predicted_Actives_Top_Hits.csv"
    final_actives_df.to_csv(output_actives_csv, index=False)
    print(f"Candidates saved to: {output_actives_csv}")
    print(f"Total actives found: {total_actives}")
else:
    print("No active candidates found in this dataset.")

print("=" * 55)
print("VIRTUAL SCREENING COMPLETE")
print(f"Total screened  : {total_processed:,}")
print(f"Total ACTIVES   : {total_actives:,}")
print("=" * 55)