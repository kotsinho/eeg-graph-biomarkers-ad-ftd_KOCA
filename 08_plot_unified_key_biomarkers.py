import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Φόρτωση δεδομένων
df = pd.read_csv("all_subjects_metrics_multiband_expanded.csv")
df = df.dropna(subset=['Group'])

# 2. Ρύθμιση αισθητικής γραφημάτων
sns.set_theme(style="whitegrid", font_scale=1.05)
palette = {'A': '#5b92e5', 'C': '#66c2a5', 'F': '#fc8d62'}
group_labels = {'A': 'Alzheimer (A)', 'C': 'Healthy (C)', 'F': 'FTD (F)'}

fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Υποσύνολα δεδομένων
df_coh_alpha = df[(df['Band'] == 'Alpha') & (df['Method'] == 'Coherence')]
df_plv_alpha = df[(df['Band'] == 'Alpha') & (df['Method'] == 'PLV')]

# -------------------------------------------------------------
# Panel (A): Βρεγματική Υπερφόρτωση (AD vs Controls)
# -------------------------------------------------------------
sns.boxplot(
    data=df_coh_alpha, x='Group', y='betweenness_P4', ax=axes[0, 0],
    order=['A', 'C', 'F'], palette=palette, width=0.5, boxprops=dict(alpha=0.85)
)
sns.stripplot(
    data=df_coh_alpha, x='Group', y='betweenness_P4', ax=axes[0, 0],
    order=['A', 'C', 'F'], color='black', alpha=0.35, jitter=0.2, size=5
)
axes[0, 0].set_title("(A) Parietal Hub Overload: betweenness_P4\n[Alpha Coherence | AD vs C: p_fdr = 1.8e-5]", fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel("Ομάδα", fontweight='bold')
axes[0, 0].set_ylabel("Betweenness Centrality (P4)", fontweight='bold')
axes[0, 0].set_xticklabels(['Alzheimer (A)', 'Control (C)', 'FTD (F)'])

# -------------------------------------------------------------
# Panel (B): Μετωπιαία Αποσύνδεση (FTD vs Controls)
# -------------------------------------------------------------
sns.boxplot(
    data=df_plv_alpha, x='Group', y='strength_Fp2', ax=axes[0, 1],
    order=['A', 'C', 'F'], palette=palette, width=0.5, boxprops=dict(alpha=0.85)
)
sns.stripplot(
    data=df_plv_alpha, x='Group', y='strength_Fp2', ax=axes[0, 1],
    order=['A', 'C', 'F'], color='black', alpha=0.35, jitter=0.2, size=5
)
axes[0, 1].set_title("(B) Frontal Disconnection: strength_Fp2\n[Alpha PLV | FTD vs C: p_fdr = 2.0e-4]", fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel("Ομάδα", fontweight='bold')
axes[0, 1].set_ylabel("Node Strength (Fp2)", fontweight='bold')
axes[0, 1].set_xticklabels(['Alzheimer (A)', 'Control (C)', 'FTD (F)'])

# -------------------------------------------------------------
# Panel (C): Διαφοροδιάγνωση AD vs FTD
# -------------------------------------------------------------
sns.boxplot(
    data=df_coh_alpha, x='Group', y='betweenness_Pz', ax=axes[1, 0],
    order=['A', 'C', 'F'], palette=palette, width=0.5, boxprops=dict(alpha=0.85)
)
sns.stripplot(
    data=df_coh_alpha, x='Group', y='betweenness_Pz', ax=axes[1, 0],
    order=['A', 'C', 'F'], color='black', alpha=0.35, jitter=0.2, size=5
)
axes[1, 0].set_title("(C) Differential Diagnosis Hub: betweenness_Pz\n[Alpha Coherence | AD vs FTD: p_adj = 0.023]", fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel("Ομάδα", fontweight='bold')
axes[1, 0].set_ylabel("Betweenness Centrality (Pz)", fontweight='bold')
axes[1, 0].set_xticklabels(['Alzheimer (A)', 'Control (C)', 'FTD (F)'])

# -------------------------------------------------------------
# Panel (D): Συνολική Αρχιτεκτονική Ολοκλήρωσης
# -------------------------------------------------------------
sns.boxplot(
    data=df_coh_alpha, x='Group', y='char_path_length', ax=axes[1, 1],
    order=['A', 'C', 'F'], palette=palette, width=0.5, boxprops=dict(alpha=0.85)
)
sns.stripplot(
    data=df_coh_alpha, x='Group', y='char_path_length', ax=axes[1, 1],
    order=['A', 'C', 'F'], color='black', alpha=0.35, jitter=0.2, size=5
)
axes[1, 1].set_title("(D) Small-World Degradation: char_path_length\n[Alpha Coherence | AD vs C: p_fdr = 1.8e-5]", fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel("Ομάδα", fontweight='bold')
axes[1, 1].set_ylabel("Characteristic Path Length (L)", fontweight='bold')
axes[1, 1].set_xticklabels(['Alzheimer (A)', 'Control (C)', 'FTD (F)'])

plt.suptitle("Βασικοί Τοπολογικοί Βιοδείκτες Δικτύου EEG στη Ζώνη Alpha (8–13 Hz)", fontsize=16, fontweight='bold', y=0.99)
plt.tight_layout()

# Αποθήκευση εικόνας σε υψηλή ανάλυση (300 DPI) για τη διπλωματική
output_fig = "unified_key_biomarkers.png"
plt.savefig(output_fig, dpi=300, bbox_inches='tight')
plt.show()

print(f"Το ενιαίο διάγραμμα αποθηκεύτηκε επιτυχώς ως '{output_fig}'!")