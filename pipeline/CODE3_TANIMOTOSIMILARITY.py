import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from rdkit import DataStructs
import random

from utils import (BASE_DIR, get_explicit_fp,
                   PIC50_ACTIVE_THRESHOLD, PIC50_INACTIVE_THRESHOLD,
                   apply_academic_style, C_HITS, C_KNOWN, C_LINE, C_DECOY)

apply_academic_style()

base_dir  = str(BASE_DIR) + "/"
input_csv = str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv")

#%%
# ==========================================
# STEP 1: Load Data & Separate Classes
# ==========================================
print("Loading dataset for Similarity Analysis...")
df = pd.read_csv(input_csv)

actives_smiles   = df[df['pIC50'] >= PIC50_ACTIVE_THRESHOLD]['canonical_smiles'].tolist()
inactives_smiles = df[df['pIC50'] <= PIC50_INACTIVE_THRESHOLD]['canonical_smiles'].tolist()

print(f"Total Actives  : {len(actives_smiles)}")
print(f"Total Inactives: {len(inactives_smiles)}")

#%%
# ==========================================
# STEP 2: Generate Fingerprints
# ==========================================
print("Generating Morgan Fingerprints for Tanimoto calculation...")

fps_active   = [fp for fp in (get_explicit_fp(s) for s in actives_smiles)   if fp is not None]
fps_inactive = [fp for fp in (get_explicit_fp(s) for s in inactives_smiles) if fp is not None]

#%%
# ==========================================
# STEP 3: Calculate Tanimoto Similarities
# ==========================================
print("Calculating Tanimoto Similarities...")

sim_active_active = []
for i in range(len(fps_active)):
    sims = DataStructs.BulkTanimotoSimilarity(fps_active[i], fps_active[i+1:])
    sim_active_active.extend(sims)

sample_inactives = random.sample(fps_inactive, min(len(fps_inactive), 1000))
sim_inactive_inactive = []
for i in range(len(sample_inactives)):
    sims = DataStructs.BulkTanimotoSimilarity(sample_inactives[i], sample_inactives[i+1:])
    sim_inactive_inactive.extend(sims)

sim_active_inactive = []
for fp_a in fps_active:
    sims = DataStructs.BulkTanimotoSimilarity(fp_a, sample_inactives)
    sim_active_inactive.extend(sims)

#%%
# ==========================================
# STEP 4: Violin Plot
# ==========================================
print("Generating Visualization...")

plot_data    = [sim_active_active, sim_inactive_inactive, sim_active_inactive]
x_labels     = ['Active–Active', 'Inactive–Inactive', 'Active–Inactive']
fill_colors  = [C_HITS, C_DECOY, C_LINE]
edge_colors  = ['#1056A0', '#888888', '#333333']

fig, ax = plt.subplots(figsize=(5.0, 3.5))

parts = ax.violinplot(plot_data, positions=[0, 1, 2],
                      showmedians=False, showextrema=False)
for pc, fc, ec in zip(parts['bodies'], fill_colors, edge_colors):
    pc.set_facecolor(fc)
    pc.set_edgecolor(ec)
    pc.set_linewidth(0.7)
    pc.set_alpha(0.82)

for i, vals in enumerate(plot_data):
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    ax.plot([i, i], [q1, q3], color='#111111', linewidth=1.5, solid_capstyle='round')
    ax.plot(i, med, 'o', color='white', markersize=4,
            markeredgecolor='#111111', markeredgewidth=0.9, zorder=5)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(x_labels, fontsize=8.5)
ax.set_ylabel('Tanimoto similarity')
ax.set_ylim(0, 1)
ax.set_title('Structural similarity distribution: PDE10A ChEMBL dataset')
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

plt.tight_layout()
output_plot = f"{base_dir}06_Tanimoto_Similarity.png"
plt.savefig(output_plot)
plt.show()
print(f"Similarity analysis complete! Graph saved to {output_plot}")
