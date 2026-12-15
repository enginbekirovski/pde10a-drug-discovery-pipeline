import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils import (BASE_DIR, get_fingerprint,
                   PIC50_ACTIVE_THRESHOLD, PIC50_INACTIVE_THRESHOLD,
                   apply_academic_style, C_HITS, C_KNOWN, C_DECOY)

apply_academic_style()

base_dir  = str(BASE_DIR) + "/"
input_csv = str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv")

#%%
# ==========================================
# STEP 1: Load Data & Prepare Target
# ==========================================
print("Loading dataset for Chemical Space Visualization...")
df = pd.read_csv(input_csv)

df = df[(df['pIC50'] >= PIC50_ACTIVE_THRESHOLD) | (df['pIC50'] <= PIC50_INACTIVE_THRESHOLD)].copy()
df = df.reset_index(drop=True)
df['Target']      = np.where(df['pIC50'] >= PIC50_ACTIVE_THRESHOLD, 1, 0)
df['Class_Label'] = df['Target'].map({1: 'Active', 0: 'Inactive'})

#%%
# ==========================================
# STEP 2: Generate Morgan Fingerprints
# ==========================================
print("Calculating 2048-bit Morgan Fingerprints...")

fp_list   = df['canonical_smiles'].apply(lambda s: get_fingerprint(s, radius=2, n_bits=2048)).tolist()
X         = pd.DataFrame(fp_list)
valid_idx = X[~X.apply(lambda r: np.any(np.isnan(r)), axis=1)].index

X        = X.loc[valid_idx].reset_index(drop=True)
y_labels = df['Class_Label'].loc[valid_idx].reset_index(drop=True)

print(f"Ready to reduce dimensions for {len(X)} molecules...")

#%%
# ==========================================
# STEP 3: PCA
# ==========================================
print("Running PCA...")
pca        = PCA(n_components=2, random_state=42)
pca_result = pca.fit_transform(X)

explained_variance = pca.explained_variance_ratio_

pca_df = pd.DataFrame({
    'Component 1': pca_result[:, 0],
    'Component 2': pca_result[:, 1],
    'Activity':    y_labels
})

fig, ax = plt.subplots(figsize=(4.5, 4.0))

layer_cfg = [
    ('Inactive', C_DECOY, 0.55, 10, 1),
    ('Active',   C_HITS,  0.80, 14, 2),
]
for cls, color, alpha, sz, zorder in layer_cfg:
    mask = pca_df['Activity'] == cls
    ax.scatter(pca_df.loc[mask, 'Component 1'], pca_df.loc[mask, 'Component 2'],
               c=color, s=sz, alpha=alpha, linewidths=0, label=cls, zorder=zorder)

ax.set_xlabel(f'PC1 ({explained_variance[0]*100:.1f}% var.)')
ax.set_ylabel(f'PC2 ({explained_variance[1]*100:.1f}% var.)')
ax.set_title('Chemical space: PDE10A ChEMBL dataset (PCA)')
ax.legend(title='Activity', markerscale=1.8, handletextpad=0.4)
ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.tight_layout()
plt.savefig(f"{base_dir}07_PCA_Plot.png")
plt.show()

#%%
# ==========================================
# STEP 4: t-SNE
# ==========================================
print("Running t-SNE... (please wait)")
tsne        = TSNE(n_components=2, random_state=42, perplexity=40, n_iter=1000)
tsne_result = tsne.fit_transform(X)

tsne_df = pd.DataFrame({
    't-SNE Dimension 1': tsne_result[:, 0],
    't-SNE Dimension 2': tsne_result[:, 1],
    'Activity':          y_labels
})

fig, ax = plt.subplots(figsize=(4.5, 4.0))

for cls, color, alpha, sz, zorder in layer_cfg:
    mask = tsne_df['Activity'] == cls
    ax.scatter(tsne_df.loc[mask, 't-SNE Dimension 1'],
               tsne_df.loc[mask, 't-SNE Dimension 2'],
               c=color, s=sz, alpha=alpha, linewidths=0, label=cls, zorder=zorder)

ax.set_xlabel('t-SNE 1')
ax.set_ylabel('t-SNE 2')
ax.set_title('Chemical space: PDE10A ChEMBL dataset (t-SNE)')
ax.legend(title='Activity', markerscale=1.8, handletextpad=0.4)
ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.tight_layout()
plt.savefig(f"{base_dir}08_tSNE_Plot.png")
plt.show()

print(f"All graphs generated and saved to {base_dir}!")
