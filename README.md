# EEG Functional Connectivity & Graph Theory Pipeline (AD vs. FTD)

Αυτό το αποθετήριο περιλαμβάνει τον πλήρη υπολογιστικό αγωγό (pipeline) για την εκτίμηση της λειτουργικής συνδεσιμότητας (Functional Connectivity) και την ανάλυση τοπολογικών δεικτών θεωρίας γράφων (Graph Theory Metrics) σε καταγραφές Ηλεκτροεγκεφαλογραφήματος (EEG) κατάστασης ηρεμίας.

---

## 📋 Μεθοδολογική Επισκόπηση

* **Προεπεξεργασία Σήματος (`01_preprocess.py`):** Φόρτωση αρχείων EEGLAB (`.set`), εφαρμογή ζωνοπερατού φίλτρου (Band-pass filtering `0.5 – 45 Hz`) και κατάτμηση σε παράθυρα (epochs) διάρκειας `2.0 s`.
* **Μέθοδοι Λειτουργικής Συνδεσιμότητας (`02_connectivity.py`):**
  * **Pearson Correlation:** Υπολογισμός γραμμικής συσχέτισης σε φιλτραρισμένα σήματα (`0.5 – 45 Hz`).
  * **Coherence (Coh):** Φασματική συνοχή μέσω εκτίμησης Multitaper.
  * **Phase Locking Value (PLV):** Συγχρονισμός φάσης ανεξάρτητα από το πλάτος (Multitaper).
  * **Weighted Phase Lag Index (wPLI):** Ανθεκτικός δείκτης υστέρησης φάσης (Multitaper) για την ελαχιστοποίηση της επίδρασης της αγωγιμότητας όγκου (volume conduction).
* **Ανάλυση Θεωρίας Γράφων (`03_graph_metrics.py`):** Υπολογισμός καθολικών (global) και τοπικών/κομβικών (nodal) μετρικών σε πολλαπλές ζώνες συχνοτήτων (Delta, Theta, Alpha, Beta, Gamma) με αναλογικό κατωφλίωμα (proportional thresholding).
* **Στατιστική Ανάλυση (`04_statistics_expanded.py`, `05_posthoc_analysis.py`):** Μη παραμετρικός έλεγχος Kruskal-Wallis μεταξύ των κλινικών ομάδων και ανά ζεύγη (post-hoc) συγκρίσεις Mann-Whitney U με διόρθωση πολλαπλών ελέγχων (FDR).

---

## 📁 Δομή Αποθετηρίου

### 1. Βασικά Scripts Αγωγού & Στατιστικής
| Αρχείο | Περιγραφή |
| :--- | :--- |
| `01_preprocess.py` | Προεπεξεργασία, φιλτράρισμα και κατάτμηση σημάτων EEG. |
| `02_connectivity.py` | Υπολογισμός πινάκων συνδεσιμότητας (Pearson, Coherence, PLV, wPLI). |
| `03_graph_metrics.py` | Εξαγωγή τοπολογικών δεικτών γράφων (Efficiency, Clustering, Betweenness κ.ά.). |
| `run_batch_pipeline_multiband_expanded.py` | Κεντρικό script μαζικής εκτέλεσης για όλα τα υποκείμενα και τις ζώνες συχνοτήτων. |
| `04_statistics_expanded.py` | Στατιστικοί έλεγχοι Kruskal-Wallis για όλες τις μετρικές και ζώνες συχνοτήτων. |
| `05_posthoc_analysis.py` | Ανά ζεύγη συγκρίσεις (Mann-Whitney U) με διόρθωση FDR. |

### 2. Scripts Οπτικοποίησης
| Αρχείο | Περιγραφή |
| :--- | :--- |
| `export_all_connectivity_matrices.py` | Εξαγωγή συγκριτικών 1×4 πινάκων συνδεσιμότητας ανά υποκείμενο (`plots/`). |
| `export_all_eeg_plots.py` | Εξαγωγή γραφημάτων προεπεξεργασμένων χρονοσειρών EEG. |
| `06_plot_key_findings.py` | Οπτικοποίηση κύριων στατιστικά σημαντικών ευρημάτων. |
| `07_show_pairwise_findings.py` | Απεικόνιση σημαντικών διαφορών ανά ζεύγη ομάδων. |
| `08_plot_unified_key_biomarkers.py` | Δημιουργία συγκεντρωτικού γραφήματος βασικών βιοδεικτών. |

### 3. Εξαγόμενα Αποτελέσματα (`.csv`) & Γραφήματα (`.png`)
* `all_subjects_metrics_multiband_expanded.csv`: Πλήρης πίνακας μετρικών γράφων ανά υποκείμενο, μέθοδο και ζώνη συχνοτήτων.
* `kruskal_wallis_expanded_results.csv`: Συνοπτικά στατιστικά αποτελέσματα Kruskal-Wallis.
* `pairwise_posthoc_results.csv`: Αποτελέσματα ανά ζεύγη συγκρίσεων μετά από διόρθωση FDR.
* `unified_key_biomarkers.png`, `pz_betweenness_comparison.png`, `multiband_all_methods_comparison.png`, `multiband_wpli_efficiency.png`, `group_method_comparison.png`: Συγκριτικά γραφήματα ευρημάτων.
* `plots/`: Φάκελος με τους τυποποιημένους 1×4 πίνακες συνδεσιμότητας (Pearson, Coherence, PLV, wPLI) για κάθε υποκείμενο.

---

## ⚙️ Οδηγίες Εκτέλεσης (Τοπικά)

*(Σημείωση: Οι φάκελοι `data/` και `venv/` εξαιρούνται μέσω `.gitignore` για λόγους μεγέθους και απορρήτου δεδομένων).*

1. Τοποθετήστε τα ακατέργαστα δεδομένα EEG στον φάκελο `data/` (δομή BIDS: `data/sub-XXX/eeg/*_eeg.set`).
2. Ενεργοποιήστε το εικονικό περιβάλλον Python (`venv`) με εγκατεστημένες τις βιβλιοθήκες `mne`, `mne-connectivity`, `bctpy`, `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`.
3. Εκτελέστε τον μαζικό υπολογισμό και τη στατιστική ανάλυση:
   ```bash
   python run_batch_pipeline_multiband_expanded.py
   python 04_statistics_expanded.py
   python 05_posthoc_analysis.py
   python export_all_connectivity_matrices.py