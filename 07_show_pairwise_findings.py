import pandas as pd

# 1. Φόρτωση των ζευγαρωτών αποτελεσμάτων
df = pd.read_csv("pairwise_posthoc_results.csv")

def display_top_pair(df_comp, name, n=10):
    print("=" * 85)
    print(f"ΣΥΓΚΡΙΣΗ: {name} (Ταξινόμηση βάσει FDR-adjusted p-value)")
    print("=" * 85)
    
    sub = df_comp[df_comp['Comparison'] == name].sort_values(by='p_fdr').reset_index(drop=True)
    if sub.empty:
        print("Δεν βρέθηκαν αποτελέσματα.")
        return
        
    disp = sub.head(n)[['Band', 'Method', 'Feature', 'Mean_G1', 'Mean_G2', 'p_value', 'p_fdr']].copy()
    disp['p_value'] = disp['p_value'].apply(lambda x: f"{x:.4e}" if x < 0.0001 else f"{x:.4f}")
    disp['p_fdr'] = disp['p_fdr'].apply(lambda x: f"{x:.4e}" if x < 0.0001 else f"{x:.4f}")
    
    # Μετονομασία στηλών για σαφήνεια
    if name == 'AD_vs_Control':
        disp.rename(columns={'Mean_G1': 'AD_Mean', 'Mean_G2': 'Ctrl_Mean'}, inplace=True)
    elif name == 'FTD_vs_Control':
        disp.rename(columns={'Mean_G1': 'FTD_Mean', 'Mean_G2': 'Ctrl_Mean'}, inplace=True)
        
    print(disp.to_string(index=False))
    
    sig_count = (sub['p_fdr'] < 0.05).sum()
    print(f"\nΣυνολικά στατιστικά σημαντικά χαρακτηριστικά (FDR p < 0.05): {sig_count}\n")

# 2. Προβολή AD vs Controls
display_top_pair(df, 'AD_vs_Control', n=10)

# 3. Προβολή FTD vs Controls
display_top_pair(df, 'FTD_vs_Control', n=10)