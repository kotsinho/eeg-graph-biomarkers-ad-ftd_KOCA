import mne
import numpy as np
import matplotlib.pyplot as plt
from mne_connectivity import spectral_connectivity_epochs
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

# 1. Φόρτωση και Προεπεξεργασία
file_path = "data/sub-084/eeg/sub-084_task-eyesclosed_eeg.set"
raw = mne.io.read_raw_eeglab(file_path, preload=True)
raw.notch_filter(freqs=50.0)
raw.filter(l_freq=0.5, h_freq=45.0)
raw.set_eeg_reference(ref_channels='average')

# Epoching (εποχές 2 δευτερολέπτων)
epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True)
epochs.drop_bad(reject=dict(eeg=100e-6))

data = epochs.get_data()
n_epochs, n_channels, n_times = data.shape
ch_names = epochs.ch_names
sfreq = epochs.info['sfreq']

print(f"Υπολογισμός συνδεσιμότητας για {n_channels} κανάλια και {n_epochs} εποχές...")

# -------------------------------------------------------------------
# Μέθοδος 1: Pearson Correlation
# -------------------------------------------------------------------
print("1/5: Υπολογισμός Pearson Correlation...")
corr_matrices = [np.corrcoef(epoch) for epoch in data]
mean_corr = np.abs(np.mean(corr_matrices, axis=0))
np.fill_diagonal(mean_corr, 0)

# -------------------------------------------------------------------
# Μέθοδοι 2, 3, 4: Coherence, PLV, wPLI (Alpha band: 8-13 Hz)
# -------------------------------------------------------------------
print("2, 3, 4/5: Υπολογισμός Coherence, PLV, wPLI...")
methods = ['coh', 'plv', 'wpli']
fmin, fmax = 8.0, 13.0

con = spectral_connectivity_epochs(
    epochs,
    method=methods,
    mode='multitaper',
    sfreq=sfreq,
    fmin=fmin,
    fmax=fmax,
    faverage=True,
    verbose=False
)

coh_mat = con[0].get_data(output='dense').squeeze()
plv_mat = con[1].get_data(output='dense').squeeze()
wpli_mat = con[2].get_data(output='dense').squeeze()

np.fill_diagonal(coh_mat, 0)
np.fill_diagonal(plv_mat, 0)
np.fill_diagonal(wpli_mat, 0)

# -------------------------------------------------------------------
# Μέθοδος 5: Granger Causality
# -------------------------------------------------------------------
print("5/5: Υπολογισμός Granger Causality...")
concat_data = np.concatenate(data[:5], axis=1)  # 5 εποχές για ταχύτητα
gc_mat = np.zeros((n_channels, n_channels))
maxlag = 3

for i in range(n_channels):
    for j in range(n_channels):
        if i != j:
            pair = np.column_stack([concat_data[i], concat_data[j]])
            res = grangercausalitytests(pair, maxlag=maxlag)
            gc_mat[j, i] = res[1][0]['ssr_ftest'][0]

np.fill_diagonal(gc_mat, 0)
if gc_mat.max() > 0:
    gc_mat = gc_mat / gc_mat.max()

# -------------------------------------------------------------------
# Οπτικοποίηση και των 5 πινάκων
# -------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
titles = ['Pearson Corr', 'Coherence (Alpha)', 'PLV (Alpha)', 'wPLI (Alpha)', 'Granger Causality']
matrices = [mean_corr, coh_mat, plv_mat, wpli_mat, gc_mat]

for ax, mat, title in zip(axes, matrices, titles):
    im = ax.imshow(mat, cmap='viridis', origin='lower')
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(n_channels))
    ax.set_yticks(range(n_channels))
    ax.set_xticklabels(ch_names, rotation=90, fontsize=6)
    ax.set_yticklabels(ch_names, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

print("Ολοκληρώθηκε ο υπολογισμός και των 5 μεθόδων!")