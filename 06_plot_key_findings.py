import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("all_subjects_metrics_multiband_expanded.csv")
df_sub = df[(df['Band'] == 'Alpha') & (df['Method'].isin(['Coherence', 'PLV']))]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 1. Coherence betweenness_Pz
sns.boxplot(data=df_sub[df_sub['Method'] == 'Coherence'], x='Group', y='betweenness_Pz', ax=axes[0], palette='Set2')
axes[0].set_title("Alpha Coherence - Betweenness Centrality (Pz)", fontweight='bold')
axes[0].set_xlabel("Ομάδα (A: AD, C: Control, F: FTD)")
axes[0].set_ylabel("Betweenness Pz")
axes[0].grid(axis='y', linestyle='--', alpha=0.5)

# 2. PLV betweenness_Pz
sns.boxplot(data=df_sub[df_sub['Method'] == 'PLV'], x='Group', y='betweenness_Pz', ax=axes[1], palette='Set2')
axes[1].set_title("Alpha PLV - Betweenness Centrality (Pz)", fontweight='bold')
axes[1].set_xlabel("Ομάδα (A: AD, C: Control, F: FTD)")
axes[1].set_ylabel("Betweenness Pz")
axes[1].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("pz_betweenness_comparison.png", dpi=300)
plt.show()
print("Το συγκριτικό γράφημα αποθηκεύτηκε ως 'pz_betweenness_comparison.png'.")