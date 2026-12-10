import mne
import numpy as np
import matplotlib.pyplot as plt

# 1. Φόρτωση raw δεδομένων
file_path = "data/sub-084/eeg/sub-084_task-eyesclosed_eeg.set"
raw = mne.io.read_raw_eeglab(file_path, preload=True)

# 2. Φιλτράρισμα
print("--- Εφαρμογή Φίλτρων ---")
# Αφαίρεση θορύβου ρεύματος στα 50 Hz
raw.notch_filter(freqs=50.0)

# Ζωνοπερατό φίλτρο 0.5 έως 45 Hz
raw.filter(l_freq=0.5, h_freq=45.0)

# 3. Επαναφορά κοινής αναφοράς (Average Reference)
raw.set_eeg_reference(ref_channels='average')

# 4. Κατάτμηση σε εποχές (Epoching) διάρκειας 2 δευτερολέπτων χωρίς επικάλυψη
epoch_duration = 2.0  # δευτερόλεπτα
epochs = mne.make_fixed_length_epochs(raw, duration=epoch_duration, preload=True)

print(f"Συνολικός αριθμός εποχών: {len(epochs)}")
print(f"Διαστάσεις δεδομένων εποχών: {epochs.get_data().shape}")  
# (αριθμός_εποχών, αριθμός_καναλιών, σημεία_ανά_εποχή)

# 5. Απόρριψη ακραίων artifacts (προαιρετικό απλό threshold peak-to-peak)
# Απορρίπτουμε εποχές με διακύμανση > 100 μV (μικροβόλτ)
reject_criteria = dict(eeg=100e-6)
epochs.drop_bad(reject=reject_criteria)
print(f"Εποχές που διατηρήθηκαν μετά το rejection: {len(epochs)}")

# 6. Οπτικοποίηση Power Spectral Density (PSD)
epochs.compute_psd(fmin=1, fmax=40).plot()
plt.show()