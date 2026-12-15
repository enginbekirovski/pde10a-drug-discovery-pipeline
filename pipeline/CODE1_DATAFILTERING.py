import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy.stats import gaussian_kde
from chembl_webresource_client.new_client import new_client
from rdkit import Chem
from utils import BASE_DIR, standardize_mol, apply_academic_style, C_HITS, C_KNOWN, C_LINE

output_dir = str(BASE_DIR) + "/"
apply_academic_style()

#%%
# ==========================================
# STEP 1: Pull IC50, Ki and Kd from ChEMBL
# ==========================================
target_id = 'CHEMBL4409'  # PDE10A Target ID
print(f"Fetching activity data for target: {target_id}...")

activity = new_client.activity
all_dfs = []
for assay_type in ["IC50", "Ki", "Kd"]:
    try:
        print(f"  Fetching {assay_type}...")
        res = activity.filter(
            target_chembl_id=target_id
        ).filter(standard_type=assay_type)
        df_tmp = pd.DataFrame.from_dict(res)
        if len(df_tmp) > 0:
            df_tmp['assay_type_fetched'] = assay_type
            all_dfs.append(df_tmp)
            print(f"    -> {len(df_tmp)} records")
    except Exception as e:
        print(f"  Warning: fetch failed for {assay_type}: {e}")

df = pd.concat(all_dfs, ignore_index=True)
count_1_original = len(df)
print(f"1. Total downloaded (IC50 + Ki + Kd): {count_1_original} records")

#%%
# ==========================================
# STEP 2: Clean the Data (NaNs)
# ==========================================
df_clean = df.dropna(subset=['standard_value', 'canonical_smiles']).copy()
count_2_no_nans = len(df_clean)

# Ensure standard_value is numeric
df_clean['standard_value'] = pd.to_numeric(df_clean['standard_value'], errors='coerce')
df_clean = df_clean.dropna(subset=['standard_value'])

#%%
# ==========================================
# STEP 3: Standardize SMILES
# ==========================================
print("Standardizing SMILES (removing salts, normalizing tautomers)...")

def smiles_to_std(smiles):
    mol = standardize_mol(smiles)
    if mol is not None:
        return Chem.MolToSmiles(mol)
    return None

df_clean['canonical_smiles'] = df_clean['canonical_smiles'].apply(smiles_to_std)
df_clean = df_clean.dropna(subset=['canonical_smiles'])

#%%
# ==========================================
# STEP 4: Create pIC50 Column
# ==========================================
def calculate_pic50(value):
    if value > 0:
        return -np.log10(value * (10**-9))
    return None

print("Converting IC50/Ki/Kd to pIC50...")
df_clean['pIC50'] = df_clean['standard_value'].apply(calculate_pic50)
df_clean = df_clean.dropna(subset=['pIC50'])

#%%
# ==========================================
# STEP 5: Aggregate duplicates with median
# ==========================================
print("Aggregating duplicate structures with median pIC50...")
df_clean = (
    df_clean
    .groupby('canonical_smiles', as_index=False)
    .agg(
        molecule_chembl_id=('molecule_chembl_id', 'first'),
        standard_value=('standard_value', 'median'),
        pIC50=('pIC50', 'median'),
    )
)
count_3_no_dupes = len(df_clean)
count_4_final_cleaned = count_3_no_dupes

# Define Activity Classes
actives_count       = len(df_clean[df_clean['pIC50'] >= 8.0])
inactives_count     = len(df_clean[df_clean['pIC50'] <= 7.0])
intermediates_count = len(df_clean[(df_clean['pIC50'] > 7.0) & (df_clean['pIC50'] < 8.0)])

#%%
# ==========================================
# STEP 6: Attrition Table (Visual)
# ==========================================
print("Generating Data Attrition Table...")

table_data = [
    ["1. Original ChEMBL Data (IC50+Ki+Kd)", count_1_original],
    ["2. Removed Missing Values (NaNs)",      count_2_no_nans],
    ["3. Deduplicated + Median pIC50",        count_3_no_dupes],
    ["4. Valid pIC50 (Cleaned Dataset)",      count_4_final_cleaned],
    ["", ""],
    ["-> Actives (pIC50 >= 8.0)",             actives_count],
    ["-> Inactives (pIC50 <= 7.0)",           inactives_count],
    ["-> Intermediates (Excluded later)",     intermediates_count],
]

stage_labels = [
    'Original ChEMBL records\n(IC50 + Ki + Kd)',
    'After removing missing values',
    'After deduplication\n(median pIC50 per compound)',
    'Cleaned dataset (valid pIC50)',
]
stage_counts = [count_1_original, count_2_no_nans, count_3_no_dupes, count_4_final_cleaned]

fig, ax = plt.subplots(figsize=(5.5, 3.5))

bar_colors = ['#BBBBBB', '#AAAAAA', '#909090', C_HITS]
y_pos = np.arange(len(stage_labels))
bars = ax.barh(y_pos[::-1], stage_counts, color=bar_colors, height=0.55, linewidth=0)

for bar, count, total in zip(bars, stage_counts, [stage_counts[0]] * 4):
    pct = f' ({count / stage_counts[0] * 100:.0f}%)' if count != stage_counts[0] else ''
    ax.text(bar.get_width() + stage_counts[0] * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{count:,}{pct}', va='center', fontsize=8)

ax.set_yticks(y_pos[::-1])
ax.set_yticklabels(stage_labels, fontsize=8.5)
ax.set_xlabel('Number of compounds')
ax.set_title('Data attrition: PDE10A ChEMBL records')
ax.set_xlim(0, stage_counts[0] * 1.25)
ax.xaxis.set_major_locator(ticker.MaxNLocator(5))

ax.annotate(
    f'Final dataset:  {actives_count:,} actives (pIC50 ≥ 8.0)  ·  '
    f'{inactives_count:,} inactives (pIC50 ≤ 7.0)  ·  '
    f'{intermediates_count:,} intermediates (excluded from modelling)',
    xy=(0, 0), xycoords='axes fraction',
    xytext=(0, -0.16), textcoords='axes fraction',
    fontsize=7.5, color='#555555', va='top'
)

plt.tight_layout()
plt.subplots_adjust(bottom=0.20)
plt.savefig(f"{output_dir}01_Data_Attrition_Table.png")
plt.show()

#%%
# ==========================================
# STEP 7: pIC50 Distribution Graph
# ==========================================
print("Generating pIC50 Distribution Graph...")

pic50_vals = df_clean['pIC50'].dropna().values

fig, ax = plt.subplots(figsize=(5.0, 3.5))

_, bins, _ = ax.hist(pic50_vals, bins=30, color=C_HITS, alpha=0.35, linewidth=0, density=True)

kde_fn  = gaussian_kde(pic50_vals)
x_kde   = np.linspace(bins[0] - 0.3, bins[-1] + 0.3, 300)
ax.plot(x_kde, kde_fn(x_kde), color=C_HITS, linewidth=1.6)

ax.axvline(7.0, color=C_LINE,  linewidth=1.0, linestyle='--', label='Inactive threshold (pIC50 ≤ 7.0)')
ax.axvline(8.0, color=C_KNOWN, linewidth=1.0, linestyle='--', label='Active threshold (pIC50 ≥ 8.0)')
ax.axvspan(8.0, bins[-1] + 0.3, alpha=0.07, color=C_KNOWN, zorder=0)
ax.axvspan(bins[0] - 0.3, 7.0, alpha=0.05, color=C_LINE,  zorder=0)

ax.set_xlabel('pIC50')
ax.set_ylabel('Density')
ax.set_title('pIC50 distribution: PDE10A ChEMBL dataset')
ax.legend(handlelength=1.5)
ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

plt.tight_layout()
plt.savefig(f"{output_dir}02_pIC50_Distribution.png")
plt.show()

#%%
# ==========================================
# STEP 8: Save Filtered Data to CSV
# ==========================================
output_csv = f"{output_dir}PDE10A_Cleaned_pIC50.csv"
df_clean[['molecule_chembl_id', 'canonical_smiles', 'standard_value', 'pIC50']].to_csv(
    output_csv, index=False
)
print(f"\nSuccess! Cleaned dataset saved to: {output_csv}")
print(f"  Total molecules : {len(df_clean)}")
print(f"  Actives         : {actives_count}")
print(f"  Inactives       : {inactives_count}")
print(f"  Intermediates   : {intermediates_count}")
