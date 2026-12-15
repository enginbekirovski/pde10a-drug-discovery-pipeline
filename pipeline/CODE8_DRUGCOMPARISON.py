import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from rdkit import DataStructs
from sklearn.decomposition import PCA

from utils import (BASE_DIR, get_explicit_fp, apply_academic_style,
                   C_HITS, C_LINE, DRUG_COLORS)

apply_academic_style()

base_dir   = str(BASE_DIR) + "/"
input_hits = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")

clinical_drugs = {
    "MK-8189":    "CC1=CN=C(C=C1)[C@H]2C[C@@H]2COC3=NC(=NC(=C3)NCC4=NN=C(S4)C)C",
    "PF-2545920": "n3c1ccccc1ccc3COc5ccc(cc5)-c2nn(C)cc2-c4ccncc4",
    "TAK-063":    "COC1=CN(N=C(C1=O)C2=CC=NN2C3=CC=CC=C3)C4=C(C=C(C=C4)N5C=CC=N5)F",
}

print("Loading hits and computing fingerprints...")
df_hits         = pd.read_csv(input_hits)
new_hits_smiles = df_hits['smiles'].tolist()

fp_hits = [fp for fp in (get_explicit_fp(s) for s in new_hits_smiles) if fp is not None]

drug_fps = {}
for name, smi in clinical_drugs.items():
    fp = get_explicit_fp(smi)
    if fp:
        drug_fps[name] = fp
    else:
        print(f"Warning: could not parse SMILES for {name}")

print("\nFigure 7: similarity to reference inhibitors...")

n_drugs = len(drug_fps)
fig, axes = plt.subplots(1, n_drugs, figsize=(2.8 * n_drugs, 3.2), sharey=True)
if n_drugs == 1:
    axes = [axes]

fig.subplots_adjust(wspace=0.08)

for ax, (drug_name, drug_fp), color in zip(axes, drug_fps.items(), DRUG_COLORS):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(drug_fp, fp_hits))

    parts = ax.violinplot(sims, positions=[0], showmedians=False, showextrema=False,
                          widths=0.7)
    for pc in parts['bodies']:
        pc.set_facecolor(color)
        pc.set_edgecolor('#444444')
        pc.set_linewidth(0.6)
        pc.set_alpha(0.80)

    q1, med, q3 = np.percentile(sims, [25, 50, 75])
    ax.plot([0, 0], [q1, q3], color='#111111', linewidth=1.8, solid_capstyle='round')
    ax.plot(0, med, 'o', color='white', markersize=4.5,
            markeredgecolor='#111111', markeredgewidth=0.9, zorder=5)

    ax.axhline(0.4, color=C_LINE, linewidth=0.8, linestyle='--', alpha=0.8)

    med_pct  = 100 * (sims > 0.4).sum() / len(sims)
    ax.set_title(f'{drug_name}\n(>{0.4:.1f}: {med_pct:.1f}%)', fontsize=8.5)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 0.6)

axes[0].set_ylabel('Tanimoto similarity')

from matplotlib.lines import Line2D
fig.legend(
    handles=[Line2D([0], [0], color=C_LINE, linestyle='--', linewidth=0.8,
                    label='Novel scaffold threshold (0.40)')],
    loc='lower center', ncol=1, bbox_to_anchor=(0.5, -0.06),
    handlelength=1.5, frameon=False, fontsize=8
)

plt.savefig(f"{base_dir}17_Drug_Similarity_Comparison.png")
plt.show()

print("Figure 8: PCA chemical space map...")

X_list, labels = [], []
for fp in fp_hits:
    arr = np.zeros(2048, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    X_list.append(arr)
    labels.append('Predicted hits')

for name, fp in drug_fps.items():
    arr = np.zeros(2048, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    X_list.append(arr)
    labels.append(name)

X     = np.array(X_list)
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
df_pca = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Class': labels})

fig, ax = plt.subplots(figsize=(4.5, 4.0))

mask = df_pca['Class'] == 'Predicted hits'
ax.scatter(df_pca.loc[mask, 'PC1'], df_pca.loc[mask, 'PC2'],
           c=C_HITS, s=10, alpha=0.45, linewidths=0, label='Predicted hits',
           rasterized=True)

drug_markers = ['D', 's', '^']
for (drug_name, _), color, marker in zip(drug_fps.items(), DRUG_COLORS, drug_markers):
    mask = df_pca['Class'] == drug_name
    ax.scatter(df_pca.loc[mask, 'PC1'], df_pca.loc[mask, 'PC2'],
               c=color, s=90, marker=marker, edgecolors='white',
               linewidths=0.7, label=drug_name, zorder=10)

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)')
ax.set_title('Chemical space: hits vs. reference inhibitors (PCA)')
ax.legend(markerscale=1.2, handletextpad=0.4, borderpad=0.5)
ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.savefig(f"{base_dir}18_Drug_PCA_Star_Map.png")
plt.show()

print("Figures 17–18 saved.")
