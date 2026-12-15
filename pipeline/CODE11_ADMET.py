import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED as QEDmod, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

from utils import (BASE_DIR, standardize_mol, apply_academic_style,
                   C_HITS, C_KNOWN, C_LINE, C_DECOY, DRUG_COLORS)

apply_academic_style()

base_dir   = str(BASE_DIR) + "/"
input_hits = str(BASE_DIR / "docking_results_final" / "prioritized_hit_list.csv")

CLINICAL_DRUGS = {
    "MK-8189":    "CC1=CN=C(C=C1)[C@H]2C[C@@H]2COC3=NC(=NC(=C3)NCC4=NN=C(S4)C)C",
    "PF-2545920": "n3c1ccccc1ccc3COc5ccc(cc5)-c2nn(C)cc2-c4ccncc4",
    "TAK-063":    "COC1=CN(N=C(C1=O)C2=CC=NN2C3=CC=CC=C3)C4=C(C=C(C=C4)N5C=CC=N5)F",
}

_p = FilterCatalogParams()
_p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS = FilterCatalog(_p)

_b = FilterCatalogParams()
_b.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK = FilterCatalog(_b)

_BASIC_N = Chem.MolFromSmarts('[N;+0;!$(N-[!#6;!#1]);!$(N-C=[O,S,N]);!n]')


def _ramp(val, ideal, cutoff):
    if val <= ideal:
        return 1.0
    if val >= cutoff:
        return 0.0
    return (cutoff - val) / (cutoff - ideal)


def compute_admet(smiles):
    mol = standardize_mol(smiles)
    if mol is None:
        return None

    mw   = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd  = Lipinski.NumHDonors(mol)
    hba  = Lipinski.NumHAcceptors(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    qed  = QEDmod.qed(mol)

    lip_viol   = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    lip_pass   = lip_viol <= 1
    veber_pass = (rotb <= 10) and (tpsa <= 140)

    gi_pass  = tpsa <= 140
    bbb_pass = (tpsa < 131.6) and (logp < 5.88)

    n_basic   = len(mol.GetSubstructMatches(_BASIC_N))
    herg_risk = (n_basic >= 1) and (logp > 3.0)

    pm         = _PAINS.GetFirstMatch(mol)
    pains_flag = pm is not None
    pains_desc = pm.GetDescription() if pains_flag else ''

    bm         = _BRENK.GetFirstMatch(mol)
    brenk_flag = bm is not None

    cns_mpo = (
        _ramp(logp, 3.0, 5.0)   # CLogP   — ideal ≤ 3
        + _ramp(logp, 2.0, 4.0) # CLogD   — approx. CLogP; ideal ≤ 2
        + _ramp(mw,  360,  500) # MW      — ideal ≤ 360 Da
        + _ramp(tpsa, 60,  90)  # TPSA    — ideal ≤ 60 Å²
        + _ramp(hbd,  0,  3.5)  # HBD     — ideal = 0
    )

    return {
        'MW':               round(mw,   2),
        'LogP':             round(logp, 2),
        'TPSA':             round(tpsa, 2),
        'HBD':              hbd,
        'HBA':              hba,
        'RotBonds':         rotb,
        'AromaticRings':    arom,
        'Fsp3':             round(fsp3, 3),
        'QED':              round(qed,  3),
        'Lipinski_viol':    lip_viol,
        'Lipinski_pass':    lip_pass,
        'Veber_pass':       veber_pass,
        'GI_pass':          gi_pass,
        'BBB_pass':         bbb_pass,
        'hERG_risk':        herg_risk,
        'PAINS_flag':       pains_flag,
        'PAINS_desc':       pains_desc,
        'Brenk_flag':       brenk_flag,
        'CNS_MPO':          round(cns_mpo, 3),
    }


print("Loading prioritized hit list...")
df_hits = pd.read_csv(input_hits)
print(f"  {len(df_hits)} compounds loaded.")

print("Computing ADMET descriptors...")
records = []
for _, row in df_hits.iterrows():
    admet = compute_admet(row['smiles'])
    if admet is None:
        continue
    admet['compound_id'] = row['compound_id']
    admet['smiles']      = row['smiles']
    admet['vina_score']  = row['vina_score']
    admet['ML_prob']     = row['Prediction_Probability']
    admet['final_rank']  = row['final_rank']
    records.append(admet)

df_admet = pd.DataFrame(records).sort_values('final_rank').reset_index(drop=True)
print(f"  ADMET computed for {len(df_admet)} compounds.")

n_total  = len(df_admet)
n_lip    = df_admet['Lipinski_pass'].sum()
n_veber  = df_admet['Veber_pass'].sum()
n_bbb    = df_admet['BBB_pass'].sum()
n_gi     = df_admet['GI_pass'].sum()
n_pains  = df_admet['PAINS_flag'].sum()
n_brenk  = df_admet['Brenk_flag'].sum()
n_herg   = df_admet['hERG_risk'].sum()
n_clean  = (~df_admet['PAINS_flag'] & ~df_admet['Brenk_flag']).sum()

print(f"\n{'='*45}")
print(f"  {'Property':<25} {'Pass':>5} / {n_total}")
print(f"{'='*45}")
print(f"  {'Lipinski Ro5':<25} {n_lip:>5}")
print(f"  {'Veber rules':<25} {n_veber:>5}")
print(f"  {'GI absorption':<25} {n_gi:>5}")
print(f"  {'BBB (Egan model)':<25} {n_bbb:>5}")
print(f"  {'No hERG concern':<25} {n_total - n_herg:>5}")
print(f"  {'PAINS clean':<25} {n_total - n_pains:>5}")
print(f"  {'Brenk clean':<25} {n_total - n_brenk:>5}")
print(f"  {'Clean (no alerts)':<25} {n_clean:>5}")
print(f"{'='*45}")
print(f"  Median QED   : {df_admet['QED'].median():.3f}")
print(f"  Median CNS MPO: {df_admet['CNS_MPO'].median():.2f} / 5.0")

out_csv = f"{base_dir}admet_results.csv"
df_admet.to_csv(out_csv, index=False)
print(f"\nFull ADMET table saved → {out_csv}")

drug_admet = {}
for name, smi in CLINICAL_DRUGS.items():
    res = compute_admet(smi)
    if res:
        drug_admet[name] = res
        print(f"  {name:12s}  QED={res['QED']:.3f}  CNS_MPO={res['CNS_MPO']:.2f}  "
              f"BBB={'✓' if res['BBB_pass'] else '✗'}  "
              f"PAINS={'✗' if res['PAINS_flag'] else '✓'}")

print("\nFigure 21: ADMET traffic-light heatmap...")

top20 = df_admet.head(20).copy()
top20['hERG_safe']    = (~top20['hERG_risk']).astype(float)
top20['PAINS_clean']  = (~top20['PAINS_flag']).astype(float)
top20['Brenk_clean']  = (~top20['Brenk_flag']).astype(float)
top20['CNS_MPO_norm'] = (top20['CNS_MPO'] / 5.0).clip(0, 1)

COL_KEYS   = ['Lipinski_pass', 'Veber_pass', 'GI_pass', 'BBB_pass',
              'hERG_safe', 'PAINS_clean', 'Brenk_clean',
              'QED', 'CNS_MPO_norm']
COL_LABELS = ['Lipinski\nRo5', 'Veber\nrules', 'GI\nabs.',  'BBB\n(Egan)',
              'hERG\nsafe',    'PAINS\nclean', 'Brenk\nclean',
              'QED',           'CNS\nMPO']
IS_BINARY  = [True, True, True, True, True, True, True, False, False]

matrix = top20[COL_KEYS].values.astype(float)

fig, ax = plt.subplots(figsize=(8.0, 5.8))
cmap_hm = plt.cm.RdYlGn
im = ax.imshow(matrix, cmap=cmap_hm, vmin=0, vmax=1, aspect='auto')

for i in range(len(top20)):
    for j, (key, binary) in enumerate(zip(COL_KEYS, IS_BINARY)):
        val = matrix[i, j]
        if binary:
            label = '✓' if val == 1.0 else '✗'
            fs    = 9.5
        else:
            label = f'{val:.2f}'
            fs    = 7.5
        tc = 'white' if (val < 0.28 or val > 0.72) else '#333333'
        ax.text(j, i, label, ha='center', va='center', fontsize=fs, color=tc)

for x in np.arange(-0.5, len(COL_KEYS), 1):
    ax.axvline(x, color='white', linewidth=0.6)
for y in np.arange(-0.5, len(top20), 1):
    ax.axhline(y, color='white', linewidth=0.6)
ax.axvline(6.5, color='white', linewidth=2.2)

ax.set_xticks(range(len(COL_LABELS)))
ax.set_xticklabels(COL_LABELS, fontsize=8.5)
ax.xaxis.set_ticks_position('top')
ax.xaxis.set_label_position('top')

row_labels = [
    f"#{int(r['final_rank']):02d}  {r['compound_id']}  "
    f"({r['vina_score']:.1f} kcal/mol)"
    for _, r in top20.iterrows()
]
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(row_labels, fontsize=7.0)
ax.set_title('ADMET profile: top 20 prioritized hits', pad=28)

cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
cb.set_label('Pass / normalized score', fontsize=7.5)
cb.ax.tick_params(labelsize=7)
cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cb.set_ticklabels(['0 (fail)', '0.25', '0.5', '0.75', '1 (pass)'])

plt.tight_layout()
plt.savefig(f"{base_dir}21_ADMET_Heatmap.png")
plt.show()

print("Figure 22: QED distribution...")

qed_hits = df_admet['QED'].values

fig, ax = plt.subplots(figsize=(4.8, 3.6))

parts = ax.violinplot([qed_hits], positions=[0],
                      showmedians=False, showextrema=False)
for pc in parts['bodies']:
    pc.set_facecolor(C_HITS)
    pc.set_edgecolor('#1056A0')
    pc.set_linewidth(0.8)
    pc.set_alpha(0.78)

q1, med, q3 = np.percentile(qed_hits, [25, 50, 75])
ax.plot([0, 0], [q1, q3], color='#111111', linewidth=1.8, solid_capstyle='round')
ax.plot(0, med, 'o', color='white', markersize=5,
        markeredgecolor='#111111', markeredgewidth=1.0, zorder=6)

# Reference drug QED points
markers = ['D', 's', '^']
for (name, data), color, marker in zip(drug_admet.items(), DRUG_COLORS, markers):
    ax.scatter(0, data['QED'], c=color, s=85, marker=marker, zorder=8,
               edgecolors='white', linewidths=0.8, label=f"{name}  ({data['QED']:.3f})")

ax.axhline(0.5, color=C_LINE, linewidth=0.9, linestyle='--',
           label='QED = 0.5 threshold')

ax.set_xticks([0])
ax.set_xticklabels([f'Predicted hits\n(n = {len(qed_hits)})'], fontsize=9)
ax.set_ylabel('QED — quantitative estimate of drug-likeness')
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.65, 0.65)
ax.set_title('Drug-likeness of virtual screening hits (QED)')
ax.legend(markerscale=1.1, handletextpad=0.4, fontsize=8,
          loc='lower right', borderpad=0.5)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

# Annotate median
ax.annotate(f'Median = {med:.3f}', xy=(0.02, med + 0.02),
            xycoords=('axes fraction', 'data'),
            fontsize=7.5, color='#333333')

plt.tight_layout()
plt.savefig(f"{base_dir}22_QED_Distribution.png")
plt.show()

print("Figure 23: property landscape...")

clean_mask   = ~df_admet['PAINS_flag'] & ~df_admet['Brenk_flag']
flagged_mask = ~clean_mask

def _bubble_size(cns_series):
    return (cns_series / 5.0 * 160 + 18).clip(18, 178)

fig, ax = plt.subplots(figsize=(5.8, 4.5))

if flagged_mask.any():
    ax.scatter(
        df_admet.loc[flagged_mask, 'vina_score'],
        df_admet.loc[flagged_mask, 'QED'],
        s=_bubble_size(df_admet.loc[flagged_mask, 'CNS_MPO']),
        c=C_DECOY, alpha=0.55, linewidths=0.4, edgecolors='#999999',
        label='PAINS / Brenk flagged', zorder=2
    )

ax.scatter(
    df_admet.loc[clean_mask, 'vina_score'],
    df_admet.loc[clean_mask, 'QED'],
    s=_bubble_size(df_admet.loc[clean_mask, 'CNS_MPO']),
    c=C_HITS, alpha=0.80, linewidths=0.5, edgecolors='#1056A0',
    label=f'No structural alerts  (n = {clean_mask.sum()})', zorder=3
)

top5_clean = df_admet[clean_mask].head(5)
for _, row in top5_clean.iterrows():
    ax.annotate(
        row['compound_id'],
        (row['vina_score'], row['QED']),
        fontsize=6.5, xytext=(4, 3), textcoords='offset points',
        color='#1056A0', zorder=5
    )

ax.axhline(0.5, color=C_LINE, linewidth=0.8, linestyle='--', alpha=0.7)
ax.text(ax.get_xlim()[0] if ax.get_xlim()[0] != 0 else df_admet['vina_score'].min() - 0.1,
        0.52, 'QED = 0.5', fontsize=7, color=C_LINE, va='bottom')

ax.set_xlabel('AutoDock Vina score (kcal mol\u207b\u00b9)')
ax.set_ylabel('QED')
ax.set_title('Hit landscape: binding affinity vs. drug-likeness\n'
             '(bubble size = CNS MPO score)')
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

legend_main = ax.legend(handletextpad=0.4, fontsize=8, loc='upper left')
ax.add_artist(legend_main)

from matplotlib.lines import Line2D
cns_handles = [
    ax.scatter([], [], s=_bubble_size(pd.Series([v])).iloc[0],
               c='#AAAAAA', edgecolors='#666666', linewidths=0.4,
               label=f'CNS MPO = {v}')
    for v in [1, 3, 5]
]
ax.legend(handles=cns_handles, title='CNS MPO', title_fontsize=7.5,
          fontsize=8, loc='lower right', handletextpad=0.4)
ax.add_artist(legend_main)

plt.tight_layout()
plt.savefig(f"{base_dir}23_Property_Landscape.png")
plt.show()

print("\nDone. Figures 21–23 and admet_results.csv saved.")
print(f"  Clean hits (no PAINS / Brenk): {clean_mask.sum()} / {n_total}")
print(f"  CNS-penetrant estimate (BBB):  {n_bbb} / {n_total}")
