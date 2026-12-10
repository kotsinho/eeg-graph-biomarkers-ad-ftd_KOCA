import os
import glob
import mne
import matplotlib
matplotlib.use('Agg')  # Χρήση non-interactive backend για μαζική αποθήκευση χωρίς παράθυρα
import matplotlib.pyplot as plt

# 1. Δημιουργία φακέλων αποθήκευσης των εικόνων
output_dir_psd = os.path.join("plots", "eeg_psd")
output_dir_raw = os.path.join("plots", "eeg_traces")
os.makedirs(output_dir_psd, exist_ok=True)
os.makedirs(output_dir_raw, exist_ok=True)

# 2. Εντοπισμός όλων των αρχείων .set
files = sorted(glob.glob(os.path.join("data", "sub-*", "eeg", "*_task-eyesclosed_eeg.set")))
print(f"Βρέθηκαν {len(files)} υποκείμενα προς οπτικοποίηση.")

for idx, fpath in enumerate(files, 1):
    sub_id = os.path.basename(fpath).split('_')[0]
    print(f"[{idx}/{len(files)}] Επεξεργασία και εξαγωγή γραφημάτων για το {sub_id}...")
    
    try:
        # Φόρτωση raw αρχείου
        raw = mne.io.read_raw_eeglab(fpath, preload=True, verbose=False)
        
        # Εφαρμογή βασικών φίλτρων
        raw.notch_filter(freqs=50.0, verbose=False)
        raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)
        raw.set_eeg_reference(ref_channels='average', verbose=False)
        
        # -------------------------------------------------------------
        # Γράφημα 1: Power Spectral Density (PSD)
        # -------------------------------------------------------------
        fig_psd = raw.compute_psd(fmin=0.5, fmax=45.0).plot(show=False)
        fig_psd.suptitle(f"Power Spectral Density (PSD) - {sub_id}", fontsize=12)
        psd_save_path = os.path.join(output_dir_psd, f"{sub_id}_psd.png")
        fig_psd.savefig(psd_save_path, dpi=200, bbox_inches='tight')
        plt.close(fig_psd)
        
        # -------------------------------------------------------------
        # Γράφημα 2: Ενδεικτικά Raw Traces (σήμα πρώτων 10 δευτερολέπτων)
        # -------------------------------------------------------------
        fig_raw = raw.plot(
            start=0,
            duration=10.0,
            n_channels=19,
            scalings=dict(eeg=40e-6),
            show=False,
            show_scrollbars=False,
            title=f"EEG Traces (First 10s) - {sub_id}"
        )
        raw_save_path = os.path.join(output_dir_raw, f"{sub_id}_traces.png")
        fig_raw.savefig(raw_save_path, dpi=200, bbox_inches='tight')
        plt.close(fig_raw)
        
    except Exception as e:
        print(f"--> Σφάλμα κατά την εξαγωγή του {sub_id}: {e}")

print("\n Ολοκληρώθηκε η εξαγωγή όλων των ηλεκτροεγκεφαλογραφημάτων!")
print(f"Τα φάσματα ισχύος (PSD) αποθηκεύτηκαν στο: {output_dir_psd}")
print(f"Τα χρονικά σήματα (Traces) αποθηκεύτηκαν στο: {output_dir_raw}")