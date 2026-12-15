import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from PIL import Image

from utils import BASE_DIR, apply_academic_style, C_HITS, C_KNOWN, C_LINE, C_DECOY

apply_academic_style()

base_dir = str(BASE_DIR) + "/"

print("Loading data...")
df = pd.read_csv(f"{base_dir}admet_results.csv")
df = df.sort_values("final_rank").reset_index(drop=True)

print(f"  {len(df)} compounds loaded.")

cols_export = [
    "final_rank", "compound_id", "smiles",
    "vina_score", "ML_prob",
    "MW", "LogP", "TPSA", "HBD", "HBA", "RotBonds",
    "QED", "CNS_MPO",
    "Lipinski_pass", "Veber_pass", "BBB_pass",
    "hERG_risk", "PAINS_flag", "PAINS_desc", "Brenk_flag",
]
top10 = df.head(10)[cols_export].copy()
top10.to_csv(f"{base_dir}top10_summary.csv", index=False)
print(f"  Top-10 summary saved → top10_summary.csv")


def mol_image(smiles, size=(320, 240)):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        img = Image.new("RGB", size, color="white")
        return np.array(img)
    AllChem.Compute2DCoords(mol)
    img = Draw.MolToImage(mol, size=size, kekulize=True)
    return np.array(img)


def border_color(row):
    if row["PAINS_flag"] or row["Brenk_flag"]:
        return "#C0392B"   # red
    if row["hERG_risk"]:
        return "#E67E22"   # orange
    return "#1A9850"       # green


print("\nFigure 24: 2D structure grid (top 10)...")

N_ROWS, N_COLS = 2, 5
fig = plt.figure(figsize=(16.0, 8.0))
fig.patch.set_facecolor("white")

outer = gridspec.GridSpec(N_ROWS, N_COLS, figure=fig,
                          hspace=0.55, wspace=0.08,
                          left=0.02, right=0.98,
                          top=0.90, bottom=0.02)

for idx, row in top10.iterrows():
    r, c  = divmod(idx, N_COLS)
    inner = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[r, c],
        height_ratios=[5, 2], hspace=0.0
    )

    ax_mol = fig.add_subplot(inner[0])
    ax_mol.imshow(mol_image(row["smiles"]), interpolation="lanczos")
    ax_mol.axis("off")

    bc = border_color(row)
    for spine in ax_mol.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(bc)
        spine.set_linewidth(3.0)

    ax_txt = fig.add_subplot(inner[1])
    ax_txt.axis("off")
    ax_txt.set_facecolor("#F7F7F7")

    bbb_sym   = "✓" if row["BBB_pass"]    else "✗"
    pains_sym = "✓" if not row["PAINS_flag"] else "✗"
    herg_sym  = "⚠" if row["hERG_risk"]   else "✓"

    annotation = (
        f"#{int(row['final_rank'])}  {row['compound_id']}\n"
        f"Vina {row['vina_score']:.1f} kcal/mol  |  ML {row['ML_prob']:.2f}\n"
        f"QED {row['QED']:.2f}  |  CNS MPO {row['CNS_MPO']:.1f}/5\n"
        f"BBB {bbb_sym}  PAINS {pains_sym}  hERG {herg_sym}"
    )
    ax_txt.text(0.5, 0.5, annotation,
                ha="center", va="center",
                fontsize=6.8, linespacing=1.55,
                transform=ax_txt.transAxes,
                fontfamily="monospace")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="white", edgecolor="#1A9850", linewidth=2.5, label="No alerts"),
    Patch(facecolor="white", edgecolor="#E67E22", linewidth=2.5, label="hERG concern"),
    Patch(facecolor="white", edgecolor="#C0392B", linewidth=2.5, label="PAINS / Brenk"),
]
fig.legend(handles=legend_elements, loc="upper right",
           fontsize=8, handlelength=1.2, borderpad=0.6,
           title="ADMET status", title_fontsize=8)

fig.suptitle("Top 10 prioritized hits: 2D structures and key properties",
             fontsize=11, y=0.97)

plt.savefig(f"{base_dir}24_Top10_Structures.png", dpi=300)
plt.show()
print("  Figure 24 saved.")


print("\nFigure 25: multi-metric comparison (top 20)...")

top20 = df.head(20).copy().reset_index(drop=True)

vina_min = top20["vina_score"].min()
vina_max = top20["vina_score"].max()
top20["vina_norm"] = (top20["vina_score"] - vina_max) / (vina_min - vina_max)

metrics = {
    "Vina score\n(normalised)": "vina_norm",
    "ML probability":           "ML_prob",
    "QED":                      "QED",
    "CNS MPO / 5":              "CNS_MPO",
}
top20["CNS_MPO"] = top20["CNS_MPO"] / 5.0   # normalise to 0–1

colors_bar = [C_HITS, C_KNOWN, "#4D9B6F", "#7B5EA7"]
y_labels   = [
    f"#{int(r.final_rank):02d}  {r.compound_id}"
    for _, r in top20.iterrows()
]

n_metrics = len(metrics)
bar_h     = 0.18
offsets   = np.linspace(-(n_metrics - 1) / 2, (n_metrics - 1) / 2, n_metrics) * bar_h
y_pos     = np.arange(len(top20))

fig, ax = plt.subplots(figsize=(7.5, 7.0))

for (label, col), color, offset in zip(metrics.items(), colors_bar, offsets):
    ax.barh(y_pos[::-1] + offset, top20[col],
            height=bar_h, color=color, alpha=0.88,
            linewidth=0, label=label)

ax.set_yticks(y_pos[::-1])
ax.set_yticklabels(y_labels, fontsize=7.5)
ax.set_xlabel("Normalised score (0 – 1)")
ax.set_title("Multi-metric profile of top 20 ranked hits")
ax.set_xlim(0, 1.18)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.axvline(0.5, color="#CCCCCC", linewidth=0.7, linestyle="--", zorder=0)

ax.legend(loc="lower right", fontsize=8,
          handlelength=1.2, handletextpad=0.4, borderpad=0.6)

for tick, (_, row) in zip(ax.get_yticklabels(), top20[::-1].iterrows()):
    tick.set_color(border_color(row))

plt.tight_layout()
plt.savefig(f"{base_dir}25_Multi_Score_Chart.png", dpi=300)
plt.show()
print("  Figure 25 saved.")

print("\n" + "=" * 60)
print(f"{'Rank':<5} {'Compound':<15} {'Vina':>7} {'ML':>6} "
      f"{'QED':>6} {'CNS':>5} {'BBB':>4} {'Clean':>6}")
print("-" * 60)
for _, row in df.head(10).iterrows():
    clean = "✓" if not (row["PAINS_flag"] or row["Brenk_flag"]) else "✗"
    bbb   = "✓" if row["BBB_pass"] else "✗"
    print(f"#{int(row['final_rank']):<4} {row['compound_id']:<15} "
          f"{row['vina_score']:>7.2f} {row['ML_prob']:>6.3f} "
          f"{row['QED']:>6.3f} {row['CNS_MPO']:>5.2f} "
          f"{bbb:>4} {clean:>6}")
print("=" * 60)
print("\nDone. Outputs: 24_Top10_Structures.png, 25_Multi_Score_Chart.png, top10_summary.csv")
