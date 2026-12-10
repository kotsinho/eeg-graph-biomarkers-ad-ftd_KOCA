import pandas as pd
import numpy as np
import scipy.stats as stats

# 1. Φόρτωση του νέου εμπλουτισμένου αρχείου
csv_file = "all_subjects_metrics_multiband_expanded.csv"
df = pd.read_csv(csv_file)
df = df.dropna(subset=['Group'])

print("=" * 80)
print(f"Φόρτωση: {csv_file}")
print(f"Σύνολο εγγραφών: {len(df)} | Σύνολο χαρακτηριστικών: {df.shape[1]}")
print("Κατανομή υποκειμένων ανά ομάδα:")
print(df[['participant_id', 'Group']].drop_duplicates()['Group'].value_counts())
print("=" * 80)

# Στήλες μεταδεδομένων που εξαιρούνται από τους στατιστικούς ελέγχους
metadata_cols = {
    'participant_id', 'Method', 'Band', 'Group', 'Gender', 'Age', 
    'MMSE', 'Education', 'description'
}
feature_cols = [c for c in df.columns if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])]

print(f"Αναλύονται {len(feature_cols)} αριθμητικά χαρακτηριστικά γράφων (Global & Nodal)...\n")

results = []

for band in df['Band'].unique():
    df_band = df[df['Band'] == band]
    for method in df_band['Method'].unique():
        df_bm = df_band[df_band['Method'] == method]
        
        for feat in feature_cols:
            groups_data = [g[feat].dropna().values for _, g in df_bm.groupby('Group')]
            
            # Απαιτούνται τουλάχιστον 2 ομάδες με έγκυρα δεδομένα
            if len(groups_data) >= 2 and all(len(g) > 1 for g in groups_data):
                try:
                    stat, p_val = stats.kruskal(*groups_data)
                    results.append({
                        'Band': band,
                        'Method': method,
                        'Feature': feat,
                        'H_stat': round(stat, 3),
                        'p_value': p_val,
                        'Significant': 'ΝΑΙ' if p_val < 0.05 else 'ΟΧΙ'
                    })
                except Exception:
                    pass

df_res = pd.DataFrame(results)

# Ταξινόμηση με βάση το p-value (από τα πιο σημαντικά στα λιγότερο σημαντικά)
df_res = df_res.sort_values(by='p_value').reset_index(drop=True)

# Αποθήκευση πλήρων αποτελεσμάτων
output_stats_csv = "kruskal_wallis_expanded_results.csv"
df_res.to_csv(output_stats_csv, index=False)

print("=" * 80)
print("TOP 25 ΠΙΟ ΣΗΜΑΝΤΙΚΑ ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ (Kruskal-Wallis, p < 0.05):")
print("=" * 80)
sig_df = df_res[df_res['p_value'] < 0.05]

if not sig_df.empty:
    # Μορφοποίηση για ευανάγνωστη εμφάνιση
    display_df = sig_df.head(25).copy()
    display_df['p_value'] = display_df['p_value'].apply(lambda x: f"{x:.4e}" if x < 0.0001 else f"{x:.4f}")
    print(display_df.to_string(index=False))
    print(f"\nΣυνολικά βρέθηκαν {len(sig_df)} στατιστικά σημαντικά χαρακτηριστικά (p < 0.05)!")
else:
    print("Δεν βρέθηκαν χαρακτηριστικά με p < 0.05.")

print(f"\nΌλα τα αποτελέσματα αποθηκεύτηκαν στο αρχείο '{output_stats_csv}'.")