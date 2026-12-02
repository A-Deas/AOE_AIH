import pandas as pd
import matplotlib.pyplot as plt 
import matplotlib.patches as mpatches
import seaborn as sns 
from pathlib import Path 

TOP_N = 30

def categorize_feature(name):
    if name.endswith("_Ever") or name.endswith("_Total") or name =="NumVisits":
        return "visit", "darkorchid"

    if any(stat in name for stat in ["Min", "Q25", "Median", "Mean", "Q75", "Max", "Std", "IndexType", "TotalNumRx"]) or name.startswith("NumRx_"):
        return "rx", "darkorange"

    return "demo", "gray"

df = pd.read_csv("/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/One_Fold_Model/One_Fold_FI/xgb_ONE_fold_FI_averaged.csv")
df = df[["feature", "mean_importance"]]
df = df.sort_values("mean_importance", ascending=False).head(TOP_N)

df["category"], df["color"] = zip(*df["feature"].apply(categorize_feature))

plt.figure(figsize=(10, max(6, 0.4 * len(df))))
sns.barplot(
    data=df,
    x="mean_importance",
    y="feature",
    palette=df["color"].tolist()
)

category_colors = {
    "Visit": "darkorchid",
    "Prescription": "darkorange",
    "Demographic": "gray"
}

legend_handles = [
    mpatches.Patch(color=color, label=cat) for cat, color in category_colors.items()
]

plt.title("Model input feature importance", fontsize=20, weight="bold")
plt.xlabel("Importance score", fontsize=20, weight="bold")
plt.ylabel("Feature", fontsize=20, weight="bold")
plt.yticks(fontsize=16)
plt.xticks(fontsize=14)

legend = plt.legend(
    handles=legend_handles,
    title="Feature type",
    loc="lower right"
)

for text in legend.get_texts():
    text.set_fontsize(16)

legend.get_title().set_fontsize(20)
legend.get_title().set_fontweight("bold")


plt.tight_layout() 
plt.savefig("/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Plots/FI/FI_One_Fold.png", dpi=300)
plt.close()