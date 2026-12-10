import mne
import numpy as np
import bct
import pandas as pd
from mne_connectivity import spectral_connectivity_epochs

# 1. Φόρτωση & Προεπεξεργασία
file_path = "data/sub-084/eeg/sub-084_task-eyesclosed_eeg.set"
raw = mne.io.read_raw_eeglab(file_path, preload=True)
raw.notch_filter(freqs=50.0, verbose=False)
raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)
raw.set_eeg_reference(ref_channels='average', verbose=False)

epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
epochs.drop_bad(reject=dict(eeg=100e-6), verbose=False)
data = epochs.get_data()
sfreq = epochs.info['sfreq']

# 2. Υπολογισμός Πινάκων Συνδεσιμότητας
# Correlation
corr_matrices = [np.corrcoef(ep) for ep in data]
mean_corr = np.abs(np.mean(corr_matrices, axis=0))

# Coherence, PLV, wPLI στο Alpha band (8-13 Hz)
con = spectral_connectivity_epochs(
    epochs, method=['coh', 'plv', 'wpli'], mode='multitaper',
    sfreq=sfreq, fmin=8.0, fmax=13.0, faverage=True, verbose=False
)
coh_mat = con[0].get_data(output='dense').squeeze()
plv_mat = con[1].get_data(output='dense').squeeze()
wpli_mat = con[2].get_data(output='dense').squeeze()

# Συμμετρικοποίηση για τις μεθόδους της MNE (αν έχουν υπολογιστεί ως άνω τριγωνικοί)
coh_mat = np.maximum(coh_mat, coh_mat.T)
plv_mat = np.maximum(plv_mat, plv_mat.T)
wpli_mat = np.maximum(wpli_mat, wpli_mat.T)

connectivity_dict = {
    'Pearson_Corr': mean_corr,
    'Coherence': coh_mat,
    'PLV': plv_mat,
    'wPLI': wpli_mat
}

# 3. Συνάρτηση Εξαγωγής Μετρικών Γράφων (BCT)
def compute_graph_metrics(adj_matrix, density=0.20):
    """
    Διατηρεί το ισχυρότερο 20% των ακμών (density thresholding)
    και υπολογίζει τις μετρικές του BCT.
    """
    W = adj_matrix.copy()
    np.fill_diagonal(W, 0)
    
    # Thresholding: διατήρηση του κορυφαίου ποσοστού ισχυρότερων ακμών
    W_thresh = bct.threshold_proportional(W, density)
    
    # Strength / Degree
    strength = bct.strengths_und(W_thresh)
    
    # Clustering Coefficient
    clustering = bct.clustering_coef_wu(W_thresh)
    
    # Μετατροπή βαρών σε μήκη (αποστάσεις) για υπολογισμό path length
    L = bct.weight_conversion(W_thresh, 'lengths')
    D, _ = bct.distance_wei(L)
    charpath, efficiency, _, _, _ = bct.charpath(D)
    
    # Betweenness Centrality
    bc = bct.betweenness_wei(L)
    
    return {
        'Mean_Strength': np.mean(strength),
        'Mean_Clustering': np.mean(clustering),
        'Characteristic_Path_Length': charpath,
        'Global_Efficiency': efficiency,
        'Mean_Betweenness': np.mean(bc)
    }

# 4. Υπολογισμός και Εκτύπωση Αποτελεσμάτων
results = []
for name, mat in connectivity_dict.items():
    metrics = compute_graph_metrics(mat, density=0.20)
    metrics['Method'] = name
    results.append(metrics)

df_results = pd.DataFrame(results)
cols = ['Method', 'Mean_Strength', 'Mean_Clustering', 'Characteristic_Path_Length', 'Global_Efficiency', 'Mean_Betweenness']
df_results = df_results[cols]

print("\n--- ΑΠΟΤΕΛΕΣΜΑΤΑ ΜΕΤΡΙΚΩΝ ΓΡΑΦΩΝ (Υποκείμενο sub-084, Alpha Band, Density 20%) ---")
print(df_results.to_string(index=False))

# Αποθήκευση σε CSV
df_results.to_csv("sub-084_graph_metrics.csv", index=False)
print("\nΤα αποτελέσματα αποθηκεύτηκαν στο 'sub-084_graph_metrics.csv'.")