import os
import glob
import mne
import numpy as np
import pandas as pd
import bct
from mne_connectivity import spectral_connectivity_epochs
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

# 1. Φόρτωση κλινικών μεταδεδομένων
participants_path = os.path.join("data", "participants.tsv")
if os.path.exists(participants_path):
    df_participants = pd.read_csv(participants_path, sep='\t')
else:
    df_participants = pd.read_csv("participants.tsv", sep='\t')

# 2. Ορισμός Ζωνών Συχνοτήτων
freq_bands = {
    'Delta': (1.0, 4.0),
    'Theta': (4.0, 8.0),
    'Alpha': (8.0, 13.0),
    'Beta':  (13.0, 30.0)
}

# 3. Συνάρτηση Εξαγωγής Πλήρων Μετρικών Γράφων (Global + Nodal)
def extract_comprehensive_bct_metrics(adj_matrix, ch_names, density=0.20):
    W = adj_matrix.copy()
    np.fill_diagonal(W, 0)
    
    # Κατωφλίωση με βάση την πυκνότητα (density thresholding)
    W_thresh = bct.threshold_proportional(W, density)
    
    # Υπολογισμός μήκους αποστάσεων
    L = bct.weight_conversion(W_thresh, 'lengths')
    D, _ = bct.distance_wei(L)
    
    # ---------------------------------------------------------
    # Α. Συνολικές Μετρικές Δικτύου (Global Metrics)
    # ---------------------------------------------------------
    finite_distances = D[np.isfinite(D) & (D > 0)]
    charpath = np.mean(finite_distances) if len(finite_distances) > 0 else np.nan
    _, global_eff, _, _, _ = bct.charpath(D)
    
    # Νέες παγκόσμιες μετρικές
    transitivity = bct.transitivity_wu(W_thresh)
    
    try:
        assortativity = bct.assortativity_wei(W_thresh, flag=0)
    except Exception:
        assortativity = np.nan
        
    try:
        _, modularity_q = bct.modularity_und(W_thresh)
    except Exception:
        modularity_q = np.nan
        
    metrics_dict = {
        'global_efficiency': global_eff,
        'char_path_length': charpath,
        'transitivity': transitivity,
        'assortativity': assortativity,
        'modularity_q': modularity_q,
        'mean_strength': np.mean(bct.strengths_und(W_thresh)),
        'mean_clustering': np.mean(bct.clustering_coef_wu(W_thresh)),
        'mean_betweenness': np.mean(bct.betweenness_wei(L))
    }
    
    # ---------------------------------------------------------
    # Β. Μετρικές ανά Κόμβο / Κανάλι (Nodal / Local Metrics)
    # ---------------------------------------------------------
    nodal_deg = bct.degrees_und(W_thresh > 0)
    nodal_str = bct.strengths_und(W_thresh)
    nodal_clust = bct.clustering_coef_wu(W_thresh)
    nodal_bc = bct.betweenness_wei(L)
    
    try:
        nodal_eff = bct.efficiency_wei(W_thresh, local=True)
    except Exception:
        nodal_eff = np.zeros(len(ch_names))
        
    try:
        nodal_eigen = bct.eigenvector_centrality_und(W_thresh)
    except Exception:
        nodal_eigen = np.zeros(len(ch_names))
        
    # Ανάθεση τιμών για κάθε κανάλι ξεχωριστά
    for idx, ch in enumerate(ch_names):
        metrics_dict[f'degree_{ch}'] = nodal_deg[idx]
        metrics_dict[f'strength_{ch}'] = nodal_str[idx]
        metrics_dict[f'clustering_{ch}'] = nodal_clust[idx]
        metrics_dict[f'betweenness_{ch}'] = nodal_bc[idx]
        metrics_dict[f'local_efficiency_{ch}'] = nodal_eff[idx]
        metrics_dict[f'eigenvector_{ch}'] = nodal_eigen[idx]
        
    return metrics_dict

# 4. Εντοπισμός αρχείων .set
files = sorted(glob.glob(os.path.join("data", "sub-*", "eeg", "*_task-eyesclosed_eeg.set")))
print(f"Βρέθηκαν {len(files)} αρχεία προς ανάλυση.")

records = []

for idx, fpath in enumerate(files, 1):
    sub_id = os.path.basename(fpath).split('_')[0]
    print(f"[{idx}/{len(files)}] Επεξεργασία υποκειμένου: {sub_id}...")
    
    try:
        # Φόρτωση & Προεπεξεργασία
        raw = mne.io.read_raw_eeglab(fpath, preload=True, verbose=False)
        raw.notch_filter(freqs=50.0, verbose=False)
        raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)
        raw.set_eeg_reference(ref_channels='average', verbose=False)
        
        epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
        epochs.drop_bad(reject=dict(eeg=100e-6), verbose=False)
        
        data = epochs.get_data()
        ch_names = epochs.ch_names
        n_epochs, n_channels, _ = data.shape
        sfreq = epochs.info['sfreq']
        
        # 1. Granger Causality (Broadband)
        concat_data = np.concatenate(data[:5], axis=1)
        gc_mat = np.zeros((n_channels, n_channels))
        for i in range(n_channels):
            for j in range(n_channels):
                if i != j:
                    pair = np.column_stack([concat_data[i], concat_data[j]])
                    res = grangercausalitytests(pair, maxlag=3)
                    gc_mat[j, i] = res[1][0]['ssr_ftest'][0]
        if gc_mat.max() > 0:
            gc_mat = gc_mat / gc_mat.max()
        gc_sym = 0.5 * (gc_mat + gc_mat.T)
        
        # 2. Pearson Correlation (Broadband)
        corr_mats = [np.corrcoef(ep) for ep in data]
        mean_corr = np.abs(np.mean(corr_mats, axis=0))
        
        # Αποθήκευση Broadband μετρικών
        for method_name, m_mat in [('Correlation', mean_corr), ('Granger', gc_sym)]:
            metrics = extract_comprehensive_bct_metrics(m_mat, ch_names, density=0.20)
            metrics['participant_id'] = sub_id
            metrics['Method'] = method_name
            metrics['Band'] = 'Broadband'
            records.append(metrics)
            
        # 3. Φασματικές Μέθοδοι (Coherence, PLV, wPLI) ανά Ζώνη
        for band_name, (fmin, fmax) in freq_bands.items():
            con = spectral_connectivity_epochs(
                epochs, method=['coh', 'plv', 'wpli'], mode='multitaper',
                sfreq=sfreq, fmin=fmin, fmax=fmax, faverage=True, verbose=False
            )
            
            coh_mat = np.maximum(con[0].get_data(output='dense').squeeze(), con[0].get_data(output='dense').squeeze().T)
            plv_mat = np.maximum(con[1].get_data(output='dense').squeeze(), con[1].get_data(output='dense').squeeze().T)
            wpli_mat = np.maximum(con[2].get_data(output='dense').squeeze(), con[2].get_data(output='dense').squeeze().T)
            
            spectral_methods = {
                'Coherence': coh_mat,
                'PLV': plv_mat,
                'wPLI': wpli_mat
            }
            
            for m_name, m_mat in spectral_methods.items():
                metrics = extract_comprehensive_bct_metrics(m_mat, ch_names, density=0.20)
                metrics['participant_id'] = sub_id
                metrics['Method'] = m_name
                metrics['Band'] = band_name
                records.append(metrics)
                
    except Exception as e:
        print(f"--> Σφάλμα στο {sub_id}: {e}")

# Ενοποίηση με participants.tsv και αποθήκευση
df_all = pd.DataFrame(records)
df_all = df_all.merge(df_participants, on='participant_id', how='left')
output_csv = "all_subjects_metrics_multiband_expanded.csv"
df_all.to_csv(output_csv, index=False)

print(f"\nΗ επεξεργασία ολοκληρώθηκε επιτυχώς!")
print(f"Το νέο εμπλουτισμένο αρχείο αποθηκεύτηκε ως '{output_csv}'.")
print(f"Συνολικές στήλες/χαρακτηριστικά: {df_all.shape[1]}")