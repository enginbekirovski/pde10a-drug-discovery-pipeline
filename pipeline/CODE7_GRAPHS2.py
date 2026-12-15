import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold

from utils import (BASE_DIR, get_explicit_fp, apply_academic_style,
                   C_HITS, C_KNOWN, C_LINE)

apply_academic_style()

base_dir     = str(BASE_DIR) + "/"
input_chembl = str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv")
input_hits   = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")

print("Loading data...")
df_chembl      = pd.read_csv(input_chembl)
chembl_actives = df_chembl[df_chembl['pIC50'] >= 8.0]['canonical_smiles'].tolist()
df_hits        = pd.read_csv(input_hits)
new_hits       = df_hits['smiles'].tolist()

print("\nFigure 4: structural novelty...")

fps_chembl = [fp for fp in (get_explicit_fp(s) for s in chembl_actives) if fp is not None]
fps_hits   = [fp for fp in (get_explicit_fp(s) for s in new_hits)       if fp is not None]

max_sim = []
for fp in fps_hits:
    sims = DataStructs.BulkTanimotoSimilarity(fp, fps_chembl)
    max_sim.append(max(sims))
max_sim = np.array(max_sim)

novel_pct = 100 * (max_sim < 0.4).sum() / len(max_sim)
high_pct  = 100 * (max_sim > 0.85).sum() / len(max_sim)

fig, ax = plt.subplots(figsize=(4.5, 3.2))

ax.hist(max_sim, bins=40, color=C_HITS, alpha=0.85, linewidth=0)

ax.axvspan(0, 0.4, color=C_HITS, alpha=0.07, zorder=0)
ax.axvline(0.40, color=C_LINE,  linewidth=0.9, linestyle='--')
ax.axvline(0.85, color=C_KNOWN, linewidth=0.9, linestyle='--')

ylim = ax.get_ylim()
ax.text(0.20, ylim[1] * 0.88, f'{novel_pct:.1f}%\nnovel',
        ha='center', va='top', fontsize=7.5, color=C_LINE,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.8))
ax.text(0.925, ylim[1] * 0.88, f'{high_pct:.1f}%\nhigh sim.',
        ha='center', va='top', fontsize=7.5, color=C_KNOWN,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.8))

ax.set_xlabel('Max Tanimoto similarity to known PDE10A actives')
ax.set_ylabel('Count')
ax.set_title('Structural novelty of predicted hits')
ax.set_xlim(0, 1)
ax.yaxis.set_major_locator(ticker.MaxNLocator(5))

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color=C_LINE,  linestyle='--', linewidth=0.9, label='Novel threshold (0.40)'),
    Line2D([0], [0], color=C_KNOWN, linestyle='--', linewidth=0.9, label='High similarity (0.85)'),
]
ax.legend(handles=legend_elements, handlelength=1.5)

plt.savefig(f"{base_dir}14_Novelty_Tanimoto.png")
plt.show()

print("Figure 5: Lipinski Ro5 grid...")

lip_data = []
for smi in new_hits:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            lip_data.append({
                'MW':  Descriptors.MolWt(mol),
                'LogP': Descriptors.MolLogP(mol),
                'HBD':  Lipinski.NumHDonors(mol),
                'HBA':  Lipinski.NumHAcceptors(mol),
            })
    except Exception as e:
        print(f"Warning: {e}")

df_lip = pd.DataFrame(lip_data)

fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.35)

# (a) MW
axes[0,0].hist(df_lip['MW'], bins=30, color=C_HITS, alpha=0.85, linewidth=0)
axes[0,0].axvline(500, color=C_LINE, linewidth=0.9, linestyle='--', label='≤ 500 Da')
axes[0,0].set_xlabel('Molecular weight (Da)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('(a) MW')
axes[0,0].legend(handlelength=1.2, borderpad=0.4)

# (b) LogP
axes[0,1].hist(df_lip['LogP'], bins=30, color=C_HITS, alpha=0.85, linewidth=0)
axes[0,1].axvline(5, color=C_LINE, linewidth=0.9, linestyle='--', label='≤ 5')
axes[0,1].set_xlabel('LogP')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('(b) LogP')
axes[0,1].legend(handlelength=1.2, borderpad=0.4)

# (c) HBD
hbd_counts = df_lip['HBD'].value_counts().sort_index()
axes[1,0].bar(hbd_counts.index, hbd_counts.values, color=C_HITS, alpha=0.85,
              width=0.6, linewidth=0)
axes[1,0].axvline(4.5, color=C_LINE, linewidth=0.9, linestyle='--', label='≤ 5')
axes[1,0].set_xlabel('H-bond donors')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('(c) HBD')
axes[1,0].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
axes[1,0].legend(handlelength=1.2, borderpad=0.4)

# (d) HBA
hba_counts = df_lip['HBA'].value_counts().sort_index()
axes[1,1].bar(hba_counts.index, hba_counts.values, color=C_HITS, alpha=0.85,
              width=0.6, linewidth=0)
axes[1,1].axvline(9.5, color=C_LINE, linewidth=0.9, linestyle='--', label='≤ 10')
axes[1,1].set_xlabel('H-bond acceptors')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('(d) HBA')
axes[1,1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
axes[1,1].legend(handlelength=1.2, borderpad=0.4)

plt.savefig(f"{base_dir}15_Lipinski_Grid.png")
plt.show()

print("Figure 6: Murcko scaffolds...")

scaffold_list = []
for smi in new_hits:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            if sc:
                scaffold_list.append(sc)
    except Exception as e:
        print(f"Warning: {e}")

scaffold_counts = pd.Series(scaffold_list).value_counts().head(10)

rank_labels = [f'Scaffold {i+1}' for i in range(len(scaffold_counts))]

fig, ax = plt.subplots(figsize=(5.0, 3.8))

bars = ax.barh(rank_labels[::-1], scaffold_counts.values[::-1],
               color=C_HITS, alpha=0.85, height=0.65, linewidth=0)

for bar, count in zip(bars, scaffold_counts.values[::-1]):
    ax.text(bar.get_width() + scaffold_counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
            str(count), va='center', fontsize=7.5)

ax.set_xlabel('Frequency')
ax.set_title('Top 10 Murcko scaffolds')
ax.xaxis.set_major_locator(ticker.MaxNLocator(5, integer=True))
ax.set_xlim(0, scaffold_counts.max() * 1.12)

plt.savefig(f"{base_dir}16_Top_Scaffolds.png")
plt.show()

print("Figures 14–16 saved.")
