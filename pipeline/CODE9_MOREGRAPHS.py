import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import networkx as nx
from math import pi
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors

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

print("Loading top hits...")
df_hits      = pd.read_csv(input_hits)
top_100_hits = df_hits['smiles'].head(100).tolist()

def get_props(smi):
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            return {
                'MW':   Descriptors.MolWt(mol)         / 500,
                'LogP': Descriptors.MolLogP(mol)        / 5,
                'HBD':  Descriptors.NumHDonors(mol)     / 5,
                'HBA':  Descriptors.NumHAcceptors(mol)  / 10,
                'TPSA': Descriptors.TPSA(mol)           / 140,
            }
    except Exception as e:
        print(f"Warning: {e}")
    return None

print("\nFigure 9: radar chart...")

hit_props = [p for p in (get_props(s) for s in top_100_hits) if p is not None]
avg_hit   = {k: float(np.mean([p[k] for p in hit_props])) for k in hit_props[0]}

categories  = ['MW', 'LogP', 'HBD', 'HBA', 'TPSA']
cat_labels  = ['MW\n(≤500)', 'LogP\n(≤5)', 'HBD\n(≤5)', 'HBA\n(≤10)', 'TPSA\n(≤140)']
N           = len(categories)
angles      = np.linspace(0, 2 * pi, N, endpoint=False).tolist()
angles     += angles[:1]

fig, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw=dict(polar=True))
ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)

for r in [0.25, 0.5, 0.75, 1.0]:
    ax.plot(np.linspace(0, 2*pi, 200), [r]*200,
            color='#CCCCCC', linewidth=0.5, zorder=0)
ax.set_rticks([])
ax.spines['polar'].set_visible(False)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(cat_labels, fontsize=8.5)

ideal = [1.0] * N + [1.0]
ax.plot(angles, ideal, color='#BBBBBB', linewidth=0.9, linestyle=':', zorder=1)

vals_hit = [avg_hit[k] for k in categories] + [avg_hit[categories[0]]]
ax.plot(angles, vals_hit, color=C_HITS, linewidth=1.8, linestyle='-', zorder=3,
        label=f'Avg. top-100 hits (n={len(hit_props)})')
ax.fill(angles, vals_hit, color=C_HITS, alpha=0.15, zorder=2)

for (name, smi), color in zip(clinical_drugs.items(), DRUG_COLORS):
    props = get_props(smi)
    if props:
        vals = [props[k] for k in categories] + [props[categories[0]]]
        ax.plot(angles, vals, color=color, linewidth=1.2, linestyle='--',
                zorder=4, label=name)

ax.set_ylim(0, 1.25)
ax.set_title('Physicochemical profile\n(normalized to Ro5 limits)', pad=18, fontsize=10)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15),
          handlelength=1.5, borderpad=0.5, fontsize=8)

plt.savefig(f"{base_dir}19_Radar_Chart.png")
plt.show()

print("Figure 10: similarity network...")

drug_fps = {name: get_explicit_fp(smi) for name, smi in clinical_drugs.items()
            if get_explicit_fp(smi) is not None}
hit_fps  = [fp for fp in (get_explicit_fp(s) for s in top_100_hits) if fp is not None]

G = nx.Graph()

for name in drug_fps:
    G.add_node(name, type='drug')

sim_threshold = 0.18

for i, hit_fp in enumerate(hit_fps):
    hit_name = f'H{i+1}'
    G.add_node(hit_name, type='hit')
    for drug_name, drug_fp in drug_fps.items():
        sim = DataStructs.TanimotoSimilarity(hit_fp, drug_fp)
        if sim >= sim_threshold:
            G.add_edge(hit_name, drug_name, weight=sim)
    for j in range(i + 1, len(hit_fps)):
        sim = DataStructs.TanimotoSimilarity(hit_fp, hit_fps[j])
        if sim >= sim_threshold:
            G.add_edge(hit_name, f'H{j+1}', weight=sim)

try:
    pos = nx.kamada_kawai_layout(G)
except Exception:
    pos = nx.spring_layout(G, k=0.4, seed=42)

drug_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'drug']
hit_nodes  = [n for n, d in G.nodes(data=True) if d['type'] == 'hit']
edges      = list(G.edges(data=True))

fig, ax = plt.subplots(figsize=(5.5, 5.0))
ax.set_facecolor('white')

edge_weights = np.array([d['weight'] for _, _, d in edges])
if len(edge_weights) > 0:
    norm_w = (edge_weights - edge_weights.min()) / (edge_weights.max() - edge_weights.min() + 1e-9)
    for (u, v, d), nw in zip(edges, norm_w):
        ax.plot(
            [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
            color='#AAAAAA', alpha=0.3 + 0.4 * nw,
            linewidth=0.4 + 1.2 * nw, zorder=1
        )

if hit_nodes:
    hx = [pos[n][0] for n in hit_nodes]
    hy = [pos[n][1] for n in hit_nodes]
    ax.scatter(hx, hy, s=18, c=C_HITS, alpha=0.65, linewidths=0,
               zorder=2, label=f'Predicted hits (n={len(hit_nodes)})')

for (name, _), color in zip(drug_fps.items(), DRUG_COLORS):
    if name in pos:
        ax.scatter(*pos[name], s=180, c=color, marker='D',
                   edgecolors='white', linewidths=0.8, zorder=5, label=name)
        ax.annotate(name, pos[name], fontsize=7.5, fontweight='bold',
                    xytext=(5, 5), textcoords='offset points',
                    color=color, zorder=6)

ax.set_title(f'Chemical similarity network  (Tanimoto ≥ {sim_threshold})')
ax.legend(markerscale=1.2, handletextpad=0.4, borderpad=0.5,
          loc='upper left', fontsize=8)
ax.axis('off')

plt.savefig(f"{base_dir}20_Similarity_Network.png")
plt.show()

print("Figures 19–20 saved.")
