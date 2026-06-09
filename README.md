# EEG Functional Connectivity — Resilience Dataset

This repository contains the functional connectivity (FC) analysis pipeline developed for a resting-state EEG study on psychological resilience. The pipeline computes **Orthogonalized Power Envelope Correlation (OPEC)** across frequency bands and tests for differences between two resting-state conditions (ECR and SST), as well as correlations with self-reported resilience scores (ARSQ questionnaire).

---

## Background & Findings

### Study Context
Participants underwent two resting-state EEG recordings under different conditions:
- **ECR** (Emotional Context Regulation) — resting state after an emotional context task
- **SST** (Stop Signal Task) — resting state after a cognitive control task

Functional connectivity was estimated using **pairwise orthogonalized power envelope correlation (OPEC)**, which removes spurious zero-lag correlations due to field spread — a key methodological issue in EEG source-level connectivity. Data was source-reconstructed and parcellated into 100 regions using the **Schaefer parcellation** with Yeo 7-network assignments.

### Key Findings (Abstract)

> Resting-state functional connectivity was compared between ECR and SST conditions in a within-subject design (N ≈ 63). Global connectivity was significantly lower in SST compared to ECR, with the effect most pronounced in the **alpha and beta bands**. Edge-wise paired t-tests (after global mean normalization) revealed widespread but spatially structured differences, particularly involving the **Default Mode Network (DMN)** and **Dorsal Attention Network (DAN)**. A subset of these differences survived Bonferroni correction, suggesting robust condition effects beyond global connectivity shifts. Correlations between connectivity and ARSQ **Discontinuity of Mind** scores revealed frequency-specific associations, primarily in the alpha band, between DMN-related connectivity and self-reported mind-wandering — consistent with prior literature on the role of alpha oscillations in internal thought.

> These results suggest that the resting-state context (post-cognitive vs. post-emotional task) modulates both global and network-specific connectivity, and that individual differences in mind-wandering are reflected in alpha-band DMN connectivity.

---

## Repository Structure

```
opec-resilience/
│
├── README.md
├── requirements.txt
├── config.py                  ← Fill in your paths here
│
├── FC/
│   ├── envelope.py            # Core OPEC implementation (modified from mne-connectivity)
│   └── Pairwise_ortho.py      # Pipeline: computes & saves connectivity matrices per subject
│
├── utils/
│   └── roi_labels.py          # Schaefer 100 ROI names, network labels, and mapping utilities
│
├── stats/
│   ├── statistics_f.py        # Core statistical utilities (Fisher-z, t-tests, ARSQ correlations)
│   ├── statistics_resilience_t_test.py     # ECR vs SST paired t-test analysis
│   └── statistics_resilience_ARSQ_correlations.py  # ARSQ score correlation analysis
│
└── visualization/
    └── visualization_FC.py    # Circular connectome graphs, flatmap visualizations
```

---

## Pipeline Overview

### Step 1 — Compute connectivity matrices (`FC/Pairwise_ortho.py`)
Runs OPEC on source-reconstructed EEG data for each subject and frequency band. Saves per-subject `.npz` files containing 100×100 connectivity matrices. Both pairwise-orthogonalized (OPEC) and plain (non-orthogonalized) versions are computed.

### Step 2 — Define ROIs and networks (`utils/roi_labels.py`)
Contains ROI names, Yeo 7-network assignments, and helper functions to aggregate parcel-level matrices into network-level matrices. Used across all analysis and visualization scripts.

### Step 3 — Statistical utilities (`stats/statistics_f.py`)
Core functions used across analyses:
- `fisher_r_to_z`: Fisher r→z transform for all subjects and bands
- `paired_edgewise_t_tests`: Edge-wise paired t-tests with multiple comparison correction
- `paired_edgewise_t_tests_norm_mean`: Same, after removing global mean connectivity per subject
- `correlate_ARSQ_with_network_edges`: Spearman/Pearson correlations with ARSQ scores + permutation testing
- Network aggregation and visualization utilities

### Step 4a — ECR vs SST comparison (`stats/statistics_resilience_t_test.py`)
Performs within-subject comparisons of connectivity across the two resting-state conditions. Tests both raw edges and mean-normalized edges. Produces circular connectome and flatmap visualizations of significant differences.

### Step 4b — ARSQ correlations (`stats/statistics_resilience_ARSQ_correlations.py`)
Correlates edge-level connectivity with ARSQ questionnaire dimensions (e.g., Discontinuity of Mind). Applies FDR and Bonferroni correction. Visualizes significant correlations.

### Step 5 — Visualization (`visualization/visualization_FC.py`)
- `plot_circular_graph_better`: Circular connectome plots using MNE, color-coded by Yeo network
- `plot_flatmap_connectivity`: Cortical flatmap overlays of connectivity effects
- `plot_cNBS`: Network-based statistics visualization

---

## Setup

### 1. Configure paths
Copy and edit `config.py`:
```python
# config.py
PROJECT_FOLDER = "/path/to/your/data"   # root folder containing resilience/ subfolders
NBT_CODE_FOLDER = "/path/to/nbt"        # path to NBT toolbox (lab-internal, see note below)
```

All analysis scripts import from `config.py` instead of `configuration.properties`.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
Scripts are structured as exploratory notebooks (using `#%%` cells). Open in VS Code, Spyder, or any IDE that supports cell execution, or convert to Jupyter with `jupytext`.

---

## Dependencies & Notes

### External / public
All listed in `requirements.txt`. Install via pip or conda.

### Lab-internal (NBT toolbox)
`Pairwise_ortho.py` uses `SignalContainer` and `BandpassFilterStep` from the NBT toolbox, which is internal to the lab. If you don't have access to NBT, you can replace these with `mne.io.read_raw_fif()` and `mne.filter.filter_data()` respectively — the rest of the pipeline is standard Python/MNE.

### Data
Source-reconstructed EEG files (`.fif` format, Schaefer 100-region parcellation) are not included in this repository. The pipeline expects them in `PROJECT_FOLDER/resilience/6.resilience_source_reconstructed_schaeffer100_yeo7/`.

---

## References
- Hipp et al. (2012). Large-scale cortical correlation structure of spontaneous oscillatory activity. *Nature Neuroscience*.
- Khan et al. (2018). Maturation trajectories of cortical resting-state networks depend on the mediating frequency band. *NeuroImage*.
- Schaefer et al. (2018). Local-Global Parcellation of the Human Cerebral Cortex. *Cerebral Cortex*.
- Yeo et al. (2011). The organization of the human cerebral cortex estimated by intrinsic functional connectivity. *Journal of Neurophysiology*.