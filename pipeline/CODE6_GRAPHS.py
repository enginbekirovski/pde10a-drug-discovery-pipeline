import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from rdkit import Chem
from rdkit.Chem import Descriptors
import random

from utils import (BASE_DIR, get_fingerprint, apply_academic_style,
                   C_HITS, C_KNOWN, C_DECOY)

apply_academic_style()

base_dir      = str(BASE_DIR) + "/"
input_chembl  = str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv")
input_hits    = str(BASE_DIR / "PDE10A_Predicted_Actives_Top_Hits.csv")
input_bigdata = str(BASE_DIR / "bigdata.csv")

print("Loading datasets...")
df_chembl      = pd.read_csv(input_chembl)
chembl_actives = df_chembl[df_chembl['pIC50'] >= 8.0]['canonical_smiles'].tolist()

df_hits  = pd.read_csv(input_hits)
new_hits = df_hits['smiles'].tolist()

skip_idx      = random.sample(range(1, 250000), 250000 - 5000)
df_random     = pd.read_csv(input_bigdata, skiprows=skip_idx)
random_decoys = df_random['smiles'].dropna().tolist()

print(f"  ChEMBL actives : {len(chembl_actives)}")
print(f"  New hits       : {len(new_hits)}")
print(f"  Random decoys  : {len(random_decoys)}")

def get_props(smiles_list):
    mw, lp = [], []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol:
                mw.append(Descriptors.MolWt(mol))
                lp.append(Descriptors.MolLogP(mol))
        except Exception as e:
            print(f"Warning: {e}")
    return np.array(mw), np.array(lp)

print("\nFigure 1: property distributions...")

mw_hits,  lp_hits  = get_props(new_hits)
mw_decoy, lp_decoy = get_props(random_decoys)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
fig.subplots_adjust(wspace=0.35)

for ax, vals_a, vals_b, ylabel, limit, lim_label in [
    (axes[0], mw_hits, mw_decoy, 'Molecular weight (Da)', 500, 'Ro5 limit (500 Da)'),
    (axes[1], lp_hits, lp_decoy, 'LogP',                   5,  'Ro5 limit (5)'),
]:
    parts = ax.violinplot(
        [vals_a, vals_b],
        positions=[0, 1],
        showmedians=False, showextrema=False,
    )
    colors = [C_HITS, C_DECOY]
    for pc, c in zip(parts['bodies'], colors):
        pc.set_facecolor(c)
        pc.set_edgecolor('#555555')
        pc.set_linewidth(0.6)
        pc.set_alpha(0.85)

    for i, vals in enumerate([vals_a, vals_b]):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color='#222222', linewidth=1.5, solid_capstyle='round')
        ax.plot(i, med, 'o', color='white', markersize=4, markeredgecolor='#222222',
                markeredgewidth=0.8, zorder=5)

    ax.axhline(limit, color=C_KNOWN, linewidth=0.9, linestyle='--', alpha=0.8,
               label=lim_label)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Predicted hits\n'  + f'(n={len(vals_a):,})',
                        'Random decoys\n' + f'(n={len(vals_b):,})'], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.legend(handlelength=1.5, borderpad=0.5)

axes[0].set_title('(a) Molecular weight')
axes[1].set_title('(b) Lipophilicity')

plt.savefig(f"{base_dir}11_Property_Comparison.png")
plt.show()

print("\nComputing Morgan fingerprints...")

all_smiles = chembl_actives + new_hits + random_decoys
raw_labels = (
    ['Known actives'] * len(chembl_actives) +
    ['Predicted hits'] * len(new_hits) +
    ['Decoys']         * len(random_decoys)
)

X_list, valid_labels = [], []
for smi, lbl in zip(all_smiles, raw_labels):
    fp = get_fingerprint(smi, radius=2, n_bits=2048)
    if not np.any(np.isnan(fp)):
        X_list.append(fp)
        valid_labels.append(lbl)
X = np.array(X_list)

print("Figure 2: global PCA...")

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
pca_df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Class': valid_labels})

fig, ax = plt.subplots(figsize=(4.5, 4.0))

layer_cfg = [
    ('Decoys',         C_DECOY, 8,  0.4, 'o'),
    ('Known actives',  C_KNOWN, 12, 0.7, 'o'),
    ('Predicted hits', C_HITS,  12, 0.7, 'o'),
]
for lbl, color, sz, alpha, marker in layer_cfg:
    mask = pca_df['Class'] == lbl
    ax.scatter(pca_df.loc[mask, 'PC1'], pca_df.loc[mask, 'PC2'],
               c=color, s=sz, alpha=alpha, linewidths=0, label=lbl, marker=marker)

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)')
ax.set_title('Global chemical space (PCA)')
ax.legend(markerscale=1.5, handletextpad=0.4)
ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.savefig(f"{base_dir}12_Global_PCA_Comparison.png")
plt.show()

print("Figure 3: t-SNE of hits (density-colored)...")

hits_idx    = [i for i, l in enumerate(valid_labels) if l == 'Predicted hits']
X_hits_only = X[hits_idx]

tsne        = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
T           = tsne.fit_transform(X_hits_only)

kde  = gaussian_kde(T.T)
dens = kde(T.T)

fig, ax = plt.subplots(figsize=(4.5, 4.0))
sc = ax.scatter(T[:, 0], T[:, 1], c=dens, cmap='Blues', s=10,
                linewidths=0, alpha=0.85)
cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
cb.set_label('Local density', fontsize=8)
cb.ax.tick_params(labelsize=7)

ax.set_xlabel('t-SNE 1')
ax.set_ylabel('t-SNE 2')
ax.set_title(f't-SNE of predicted hits (n = {len(hits_idx):,})')
ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.savefig(f"{base_dir}13_Hits_Only_tSNE.png")
plt.show()

print("Figures 11–13 saved.")
