import os
import glob
import numpy as np
import mne
from mne_connectivity import spectral_connectivity_epochs
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 1. Ρυθμίσεις Φακέλων & Παραμέτρων
# -------------------------------------------------------------
DATA_DIR = "data"
OUTPUT_DIR = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Ζώνη συχνοτήτων Alpha (8 - 13 Hz)
FMIN, FMAX = 8.0, 13.0

# Εντοπισμός αρχείων EEG (.set)
subject_files = sorted(glob.glob(os.path.join(DATA_DIR, "sub-*", "eeg", "*_eeg.set")))
if not subject_files:
    subject_files = sorted(glob.glob(os.path.join(DATA_DIR, "*", "*.set")))

print(f"Εντοπίστηκαν {len(subject_files)} αρχεία υποκειμένων.")

def to_top_left_triangle(mat):
    """
    Μορφοποιεί τον πίνακα ώστε με origin='lower' τα δεδομένα να εμφανίζονται
    ομοιόμορφα στο πάνω αριστερά τρίγωνο (με μηδενισμένη διαγώνιο & κάτω δεξιά τρίγωνο).
    """
    mat = np.squeeze(mat)
    if mat.ndim > 2:
        mat = mat.mean(axis=-1)
    # Αν η mne-connectivity επέστρεψε μόνο το άνω τρίγωνο (κάτω μηδενικό),
    # το μεταφέρουμε στο κάτω τρίγωνο μέσω ανάστροφης (mat.T)
    if np.allclose(np.tril(mat, -1), 0) and not np.allclose(np.triu(mat, 1), 0):
        mat = mat.T
    # Κρατάμε αυστηρά το κάτω τρίγωνο (k=-1), το οποίο με origin='lower' φαίνεται πάνω αριστερά
    return np.tril(mat, k=-1)

# -------------------------------------------------------------
# 2. Κύριος Βρόχος Επεξεργασίας και Σχεδίασης
# -------------------------------------------------------------
for file_path in subject_files:
    sub_id = os.path.basename(file_path).split("_")[0]
    output_png = os.path.join(OUTPUT_DIR, f"{sub_id}_connectivity_matrices.png")
    
    # Φόρτωση EEG & Band-pass Φιλτράρισμα (0.5 - 45 Hz)
    raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
    raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)
    
    ch_names = raw.ch_names
    n_ch = len(ch_names)
    
    # Κατάτμηση σε παράθυρα (epochs) 2.0 δευτερολέπτων
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
    
    # ---------------------------------------------------------
    # Μέθοδος 1: Pearson Correlation (Broadband)
    # ---------------------------------------------------------
    raw_data = raw.get_data()
    raw_data -= np.mean(raw_data, axis=1, keepdims=True)
    pearson_mat = to_top_left_triangle(np.abs(np.corrcoef(raw_data)))

    # ---------------------------------------------------------
    # Μέθοδοι 2, 3, 4: Coherence, PLV, wPLI (Alpha Band)
    # ---------------------------------------------------------
    con = spectral_connectivity_epochs(
        epochs,
        method=['coh', 'plv', 'wpli'],
        mode='multitaper',
        sfreq=raw.info['sfreq'],
        fmin=FMIN,
        fmax=FMAX,
        faverage=True,
        mt_bandwidth=2.0,
        verbose=False
    )
    
    coh_mat = to_top_left_triangle(con[0].get_data(output='dense'))
    plv_mat = to_top_left_triangle(con[1].get_data(output='dense'))
    wpli_mat = to_top_left_triangle(con[2].get_data(output='dense'))

    # ---------------------------------------------------------
    # 3. Σχεδίαση 1x4 (Χωρίς Granger Causality)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(f"Connectivity Matrices - {sub_id}", fontsize=15, y=1.03, fontweight='bold')

    panels = [
        (pearson_mat, "Pearson Corr", 1.0),
        (coh_mat, "Coherence (Alpha)", 1.0),
        (plv_mat, "PLV (Alpha)", 1.0),
        (wpli_mat, "wPLI (Alpha)", 1.0)
    ]

    for ax, (mat, title, vmax) in zip(axes, panels):
        im = ax.imshow(mat, cmap='viridis', origin='lower', vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(range(n_ch))
        ax.set_xticklabels(ch_names, rotation=90, fontsize=8)
        ax.set_yticks(range(n_ch))
        ax.set_yticklabels(ch_names, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Αποθηκεύτηκε: {output_png}")

print("Η εξαγωγή όλων των πινάκων συνδεσιμότητας ολοκληρώθηκε!")