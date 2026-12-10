import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

# 1. Φόρτωση δεδομένων
df = pd.read_csv("all_subjects_metrics_multiband_expanded.csv")
df = df.dropna(subset=['Group'])

# Φόρτωση των στατιστικά σημαντικών χαρακτηριστικών από το προηγούμενο βήμα
df_kruskal = pd.read_csv("kruskal_wallis_expanded_results.csv")
top_features = df_kruskal[df_kruskal['p_value'] < 0.05].head(50)  # Ανάλυση στα top 50

results_pairwise = []
pairs = [('A', 'C', 'AD_vs_Control'), ('F', 'C', 'FTD_vs_Control'), ('A', 'F', 'AD_vs_FTD')]

for _, row in top_features.iterrows():
    band = row['Band']
    method = row['Method']
    feat = row['Feature']
    
    sub_df = df[(df['Band'] == band) & (df['Method'] == method)]
    
    for g1, g2, comp_name in pairs:
        vals1 = sub_df[sub_df['Group'] == g1][feat].dropna().values
        vals2 = sub_df[sub_df['Group'] == g2][feat].dropna().values
        
        if len(vals1) > 1 and len(vals2) > 1:
            u_stat, p_val = stats.mannwhitneyu(vals1, vals2, alternative='two-sided')
            results_pairwise.append({
                'Comparison': comp_name,
                'Band': band,
                'Method': method,
                'Feature': feat,
                'U_stat': round(u_stat, 2),
                'p_value': p_val,
                'Mean_G1': round(np.mean(vals1), 3),
                'Mean_G2': round(np.mean(vals2), 3)
            })

df_pair = pd.DataFrame(results_pairwise)

# Διόρθωση False Discovery Rate (FDR - Benjamini-Hochberg) ανά σύγκριση
df_pair['p_fdr'] = 1.0
for comp in df_pair['Comparison'].unique():
    mask = df_pair['Comparison'] == comp
    _, p_adj, _, _ = multipletests(df_pair.loc[mask, 'p_value'], method='fdr_bh')
    df_pair.loc[mask, 'p_fdr'] = p_adj

df_pair['Significant_FDR'] = df_pair['p_fdr'] < 0.05
df_pair = df_pair.sort_values(by=['Comparison', 'p_fdr']).reset_index(drop=True)

# Αποθήκευση
output_file = "pairwise_posthoc_results.csv"
df_pair.to_csv(output_file, index=False)

print("=" * 85)
print("ΚΟΡΥΦΑΙΑ ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ ΓΙΑ ΔΙΑΦΟΡΟΔΙΑΓΝΩΣΗ AD vs FTD (FDR-corrected p < 0.05):")
print("=" * 85)
ad_ftd = df_pair[(df_pair['Comparison'] == 'AD_vs_FTD') & (df_pair['Significant_FDR'])]
if not ad_ftd.empty:
    disp = ad_ftd[['Band', 'Method', 'Feature', 'Mean_G1', 'Mean_G2', 'p_fdr']].head(15).copy()
    disp.columns = ['Band', 'Method', 'Feature', 'AD_Mean', 'FTD_Mean', 'p_adj']
    print(disp.to_string(index=False))
else:
    print(df_pair[df_pair['Comparison'] == 'AD_vs_FTD'][['Band', 'Method', 'Feature', 'p_value']].head(10).to_string(index=False))

print(f"\nΌλα τα ζευγαρωτά αποτελέσματα αποθηκεύτηκαν στο '{output_file}'.")