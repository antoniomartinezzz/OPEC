"""
Pairwise_ortho.py
-----------------
Computes Orthogonalized Power Envelope Correlation (OPEC) on source-reconstructed
EEG/MEG data and saves per-subject connectivity matrices.


"""

import sys
import os
import mne
import numpy as np
from tqdm import tqdm
from FC.envelope import envelope_correlation

# ── Load paths from config ────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROJECT_FOLDER

project_path = PROJECT_FOLDER

# ── Helper functions ──────────────────────────────────────────────────────────

def ignore_file(file_name):
    """Skip non-.fif files and the forward solution file."""
    return not(os.path.splitext(file_name)[-1] == '.fif') or "fsaverage_64_ch-fwd.fif" in file_name

def load_raw(file_path):
    """Load a .fif file using MNE."""
    return mne.io.read_raw_fif(file_path, preload=True, verbose=False)

def bandpass_filter(raw, l_freq, h_freq):
    """Apply bandpass filter to a copy of the raw signal."""
    raw_filtered = raw.copy()
    raw_filtered.filter(
        l_freq, h_freq,
        fir_window='hamming',
        fir_design='firwin',
        phase='zero',
        pad='reflect_limited',
        verbose=False
    )
    return raw_filtered

# ── Configuration ─────────────────────────────────────────────────────────────

data_folder      = os.path.join(project_path, 'resilience/6.resilience_source_reconstructed_schaeffer100_yeo7')
save_folder      = os.path.join(project_path, 'resilience/7.resilience_OPEC_whole_Pairwise')
save_folder_plain = os.path.join(project_path, 'resilience/7.resilience_OPEC_whole_Plain')

all_files = os.listdir(data_folder)
to_analyze_files = [os.path.join(data_folder, f) for f in all_files if not ignore_file(f)]

# Classical frequency bands
frequency_bands = {
    'delta': [1,  4],
    'theta': [4,  8],
    'alpha': [8,  13],
    'beta':  [13, 30],
    'gamma': [30, 45],
}

# Epoch parameters
use_epochs      = False
overlap_enabled = True
overlap         = 1/2    # 50% overlap
duration        = 15.0   # seconds

os.makedirs(save_folder, exist_ok=True)
os.makedirs(save_folder_plain, exist_ok=True)

# ── Main loop ─────────────────────────────────────────────────────────────────

for file in tqdm(to_analyze_files):
    raw = load_raw(file)
    tmax = duration - 1.0 / raw.info["sfreq"]

    OPEC_per_freq  = {}
    plain_C_per_freq = {}

    for f_band, (l_freq, h_freq) in frequency_bands.items():
        raw_filtered = bandpass_filter(raw, l_freq, h_freq)
        print(f"Computing OPEC for {f_band}: {l_freq}–{h_freq} Hz")

        if use_epochs:
            sfreq = raw_filtered.info['sfreq']
            data  = raw_filtered.get_data()
            epoch_length    = int(duration * sfreq)

            if overlap_enabled:
                overlap_samples = int(epoch_length * overlap)
                step            = epoch_length - overlap_samples
                n_epochs        = (data.shape[1] - epoch_length) // step + 1
                epochs_ts = np.array([
                    data[:, i*step : i*step + epoch_length]
                    for i in range(n_epochs)
                ])
            else:
                events = mne.make_fixed_length_events(raw_filtered, duration=duration)
                epochs = mne.Epochs(
                    raw_filtered, events=events,
                    tmin=0, tmax=tmax,
                    baseline=None,
                    reject=dict(eeg=40e-6),
                    verbose=False
                )
                epochs_ts = epochs.get_data()

            corr_obj       = envelope_correlation(epochs_ts, absolute=False, orthogonalize="pairwise", log=True)
            corr_obj_plain = envelope_correlation(epochs_ts, absolute=False, orthogonalize=False,    log=True)

        else:
            # Whole signal (no epoching)
            corr_obj       = envelope_correlation([raw_filtered.get_data()], absolute=False, orthogonalize="pairwise", log=True)
            corr_obj_plain = envelope_correlation([raw_filtered.get_data()], absolute=False, orthogonalize=False,    log=True)

        corr = corr_obj.combine(combine='median').get_data(output="dense")[:, :, 0]
        OPEC_per_freq[f_band] = corr

        corr_plain = corr_obj_plain.combine(combine='median').get_data(output="dense")[:, :, 0]
        plain_C_per_freq[f_band] = corr_plain

    # Save
    file_name  = os.path.splitext(os.path.basename(file))[0]
    np.savez(os.path.join(save_folder,       f"{file_name}.npz"), **OPEC_per_freq)
    np.savez(os.path.join(save_folder_plain, f"{file_name}.npz"), **plain_C_per_freq)