import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ==============================
# SETTINGS FOR PUBLICATION
# ==============================
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 9})

# ==============================
# LOAD DATASET
# ==============================
df = pd.read_csv("risk_factors_cervical_cancer.csv")
df.replace("?", np.nan, inplace=True)
df = df.apply(pd.to_numeric)

# ==============================
# 1️⃣ MISSING VALUES HEATMAP
# ==============================
plt.figure(figsize=(12,6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.tight_layout()
plt.savefig("Figure1_Missing_Heatmap.png")
plt.show()


# ==============================
# 2️⃣ FEATURE DISTRIBUTION GRID
# ==============================
numeric_cols = df.select_dtypes(include=np.number).columns[:12]

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    sns.histplot(df[col], bins=20, ax=axes[i])
    axes[i].set_title(col)

for j in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[j])

plt.suptitle("Distribution of Key Features", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("Figure2_Feature_Distributions.png")
plt.show()


# ==============================
# 3️⃣ CORRELATION HEATMAP
# ==============================
plt.figure(figsize=(12,10))
corr = df.corr()
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("Figure3_Correlation_Heatmap.png")
plt.show()


# ==============================
# 4️⃣ TOP INFLUENTIAL FEATURES vs BIOPSY
# ==============================
target_corr = corr["Biopsy"].abs().sort_values(ascending=False)
top_features = target_corr.index[1:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, feature in enumerate(top_features):
    sns.barplot(x="Biopsy", y=feature, data=df, ax=axes[i])
    axes[i].set_title(f"{feature} vs Biopsy")

for j in range(len(top_features), len(axes)):
    fig.delaxes(axes[j])

plt.suptitle("Top Influential Features vs Biopsy", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("Figure4_Top_Features_vs_Biopsy.png")
plt.show()