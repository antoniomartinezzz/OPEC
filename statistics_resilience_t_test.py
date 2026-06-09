#%%
from config import PROJECT_FOLDER
project_path = PROJECT_FOLDER
import sys
import matplotlib.pyplot as plt
import mne
import os
#import seaborn as sns
import scipy.stats as stats
import numpy as np
from FC.roi_labels import network_labels, network_labels_form, roi_label, roi_label_map
# Additional imports for statistical testing
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from FC.statistics_f import fisher_r_to_z, paired_edgewise_t_tests_norm_mean
import random
from FC.visualization_FC import plot_circular_graph_better, load_polygons_from_json, plot_flatmap_connectivity, plot_cNBS
import json
import matplotlib as mpl

def extract_subject_id_resilience(file_path):
        filename = os.path.basename(file_path)

        split = filename.split('.')
        subject_id = split[-4]
        subject_id = subject_id[-3:]
        return int(subject_id)

def load_connectivity_correction(files, freq_band, correction = 1):
    """
    Loads connectivity matrices for a given frequency band from a list of file paths.
    Returns a dictionary where keys are subject IDs and values are connectivity matrices.

    Parameters:
    - files: List of file paths.
    - freq_band: The index of the frequency band to load (0 for delta, 1 for theta, etc.).

    Returns:
    - connectivity_dict: Dictionary of connectivity matrices indexed by subject IDs.
    """
    connectivity_dict = {}
    
    for file in files:
        subject_id = extract_subject_id_resilience(file)
        connectivity_matrix = (np.load(file)[freq_band]/correction) # Load the matrix for the specified frequency band
        connectivity_dict[subject_id] = connectivity_matrix  # Store in the dictionary with subject ID as key
    
    return connectivity_dict


correlation_folder = os.path.join(project_path,'resilience/7.resilience_OPEC_whole_Pairwise')#this folder contains the correlations matrices
plain_correlation_folder = os.path.join(project_path,'resilience/7.resilience_OPEC_whole_Plain')#this folder contains the correlations matrices
corr_files = os.listdir(correlation_folder)

frequency_bands = {
             'delta': [1,4],
             'theta': [4,8],
             'alpha':[8,13],
             'beta':[13,30],
             'gamma':[30,45]
}

#Get file paths for each group
ECR_corr = [os.path.join(correlation_folder, file) for file in corr_files if (file.split('.')[-2].split('_')[0] == 'ECR')]
SST_corr = [os.path.join(correlation_folder, file) for file in corr_files if (file.split('.')[-2].split('_')[0] == 'SST')]

#get file base name
ECR_corr_plain = [os.path.join(plain_correlation_folder, file) for file in corr_files if (file.split('.')[-2].split('_')[0] == 'ECR')]
SST_corr_plain = [os.path.join(plain_correlation_folder, file) for file in corr_files if (file.split('.')[-2].split('_')[0] == 'SST')]


#%%
correction = 0.57845 #Hipp et al 2012 

# Load data for all frequency bands
#strucutre is {'band': {id: (nrois, nrois)}}
all_corrs_ECR = {f_band: load_connectivity_correction(ECR_corr, f_band, correction=correction) for f_band in frequency_bands.keys()}
all_corrs_SST = {f_band: load_connectivity_correction(SST_corr, f_band, correction=correction) for f_band in frequency_bands.keys()}

all_corrs_ECR_plain = {f_band: load_connectivity_correction(ECR_corr_plain, f_band, correction=1) for f_band in frequency_bands.keys()}
all_corrs_SST_plain = {f_band: load_connectivity_correction(SST_corr_plain, f_band, correction=1) for f_band in frequency_bands.keys()}

#Computes fisher r to z transform 
#strucutre is {'band': {id: (nrois, nrois)}}
all_corrs_ECR_z = fisher_r_to_z(all_corrs_ECR)
all_corrs_SST_z = fisher_r_to_z(all_corrs_SST)
all_corrs_ECR_z_plain = fisher_r_to_z(all_corrs_ECR_plain)
all_corrs_SST_z_plain = fisher_r_to_z(all_corrs_SST_plain)


#TODO keep or no?
'''
sig_conn_ECR = group_level_significant_connectivity(all_corrs_ECR_z)
sig_conn_SST = group_level_significant_connectivity(all_corrs_SST_z)
sig_conn_ECR_plain = group_level_significant_connectivity(all_corrs_ECR_z_plain)
sig_conn_SST_plain = group_level_significant_connectivity(all_corrs_SST_z_plain)'''



#%% DISTRIBUGTIO z values OF CONN , random 5 positions of con matrix
random_positions = [(random.randint(0, 99), random.randint(0, 99)) for _ in range(5)]

# Plot the distribution of the connectivity values at each position
plt.figure(figsize=(12, 4))

for idx, (i, j) in enumerate(random_positions):
    all_corrs_freq_band = np.array(list(all_corrs_ECR_z['beta'].values()))[:, :100, :100]
    connectivity_values = all_corrs_freq_band[:, i, j]  # Extract values across subjects
    plt.subplot(1, 5, idx + 1)  # Create subplot for each position
    plt.hist(connectivity_values, bins=20, alpha=0.7, edgecolor="black")
    plt.title(f"Position ({i}, {j})")
    plt.xlabel("OAEC")
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

#%%#%% DISTRIBUGTIO N OF CONN , random 5 positions of con matrix

random_positions = [(random.randint(0, 99), random.randint(0, 99)) for _ in range(5)]

# Plot the distribution of the connectivity values at each position
plt.figure(figsize=(12, 4))

for idx, (i, j) in enumerate(random_positions):
    all_corrs_freq_band = np.array(list(all_corrs_SST_z['beta'].values()))[:, :100, :100]
    connectivity_values = all_corrs_freq_band[:, i, j]  # Extract values across subjects
    plt.subplot(1, 5, idx + 1)  # Create subplot for each position
    plt.hist(connectivity_values, bins=20, alpha=0.7, edgecolor="black")
    plt.title(f"Position ({i}, {j})")
    plt.xlabel("OAEC")
    plt.ylabel("Frequency (N = 63)")

plt.tight_layout()
plt.show()


# %% #code to create a dictionary of the Recording lenght for each subject, I was using it to check for effect on length on pairwise comparisons.
#when applying bonfferroni correction effect is not significant 
'''from nbt.signal_container import SignalContainer
from nbt.preprocessing import BandpassFilterStep
from mne.time_frequency import psd_array_welch

data_folder = os.path.join(project_path,'resilience/6.resilience_source_reconstructed_schaeffer100_yeo7') #this folder contains the source reconstructed and parcellated data (100 Schaffer)

def ignore_file(file_name):
    return not(os.path.splitext(file_name)[-1] == '.fif') or "fsaverage_64_ch-fwd.fif" in file_name

all_files = os.listdir(data_folder)
to_analyze_files = [os.path.join(data_folder, file) for file in all_files if not ignore_file(file)]

ECR_files = [file for file in to_analyze_files if (file.split('.')[-2].split('_')[0] == 'ECR')]
SST_files = [file for file in to_analyze_files if (file.split('.')[-2].split('_')[0] == 'SST') ]

duration_dict_ECR = {}
duration_dict_SST = {}

for file in ECR_files:
    signal_container = SignalContainer(file)
    signal_container.load()
    #duration = signal_container.raw.duration
    duration = signal_container.raw.times[-1] #no attribute duration in last update MNE ! ??
    id = extract_subject_id_resilience(file)
    duration_dict_ECR[id] = duration
    
for file in SST_files:
    signal_container = SignalContainer(file)
    signal_container.load()
    duration = signal_container.raw.times[-1]
    id = extract_subject_id_resilience(file)
    duration_dict_SST[id] = duration
  

from FC.statistics_f import global_connectivity


global_connectivity_ECR = {band: global_connectivity(all_corrs_ECR_z, band) for band in frequency_bands.keys()}
global_connectivity_SST = {band: global_connectivity(all_corrs_SST_z, band) for band in frequency_bands.keys()}


# %% BOXPLOTS FOR GLOBAL CONNECTIVITY + PAIRED T-TESTS

import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

# Extract frequency bands
bands = list(frequency_bands.keys())

# Sort subject IDs to ensure matching order in both groups
common_subjects = sorted(set(global_connectivity_ECR[bands[0]].keys()) & set(global_connectivity_SST[bands[0]].keys()))

# Prepare data
ecr_data = {band: [global_connectivity_ECR[band][subj] for subj in common_subjects] for band in bands}
sst_data = {band: [global_connectivity_SST[band][subj] for subj in common_subjects] for band in bands}

# Perform paired t-tests and store p-values
p_values = {}
for band in bands:
    t_stat, p_val = ttest_rel(sst_data[band], ecr_data[band])
    p_values[band] = p_val

# Plot
plt.figure(figsize=(10, 5), dpi=150)

for i, band in enumerate(bands):
    x_positions = [i - 0.1, i + 0.1]  # Offset for group separation
    data_ecr = ecr_data[band]
    data_sst = sst_data[band]

    # Boxplots
    bp = plt.boxplot([data_ecr, data_sst],
                     positions=x_positions,
                     widths=0.15,
                     patch_artist=True,
                     showfliers=False,
                     boxprops=dict(facecolor='lightblue'),
                     medianprops=dict(color='black'))

    # Add individual data points
    for j in range(len(common_subjects)):
        plt.plot(x_positions, [data_ecr[j], data_sst[j]], 'o-', color='gray', alpha=0.6, linewidth=0.8)

    # Add p-value annotation
    plt.text(i, max(data_ecr + data_sst) + 0.01, f"p = {p_values[band]:.3f}", ha='center', fontsize=8)

# Customize x-axis
plt.xticks(range(len(bands)), bands)
plt.ylabel("Global Connectivity")
plt.title("Paired Comparison of Global Connectivity Across Frequency Bands")
plt.tight_layout()
plt.show()

import numpy as np
from scipy.stats import spearmanr, pearsonr

def check_length_vs_global(global_conn, duration_dict, method='spearman'):
    """
    For each freq‐band, correlate mean connectivity with recording length.

    Parameters
    ----------
    global_conn : dict[band -> {subj: float}]
      Precomputed mean connectivity per subject, per band.
    duration_dict : dict{subj: float}
      Recording length per subject, per band.
    method : 'spearman' or 'pearson'

    Prints out r and p for each band.
    """
    corrfunc = spearmanr if method=='spearman' else pearsonr

    for band in global_conn:
        # subjects in both dicts
        subs = sorted(set(global_conn[band]) & set(duration_dict))
        if not subs:
            continue

        lengths   = np.array([duration_dict[s]    for s in subs])
        mean_conn = np.array([global_conn[band][s]      for s in subs])

        r, p = corrfunc(lengths, mean_conn)
        print(f"{band:>8s}: {method} r = {r:+.3f}, p = {p:.3g} "
              f" (n={len(subs)})")

def plot_length_vs_mean_conn(global_conn_dict, duration_dict, condition_name):
    """
    For each band in global_conn_dict, make a scatter of
    (recording length, mean connectivity) and fit a line.
    
    Parameters
    ----------
    global_conn_dict : dict
        freq_band -> { subject_id: mean_connectivity }
    duration_dict : dict
        subject_id -> recording_length (same for all bands)
    condition_name : str
        e.g. 'ECR' or 'SST'
    """
    for band, conn_by_subj in global_conn_dict.items():
        # intersect subjects
        subs = sorted(set(conn_by_subj) & set(duration_dict))
        if not subs:
            continue
        
        lengths = np.array([duration_dict[s]    for s in subs])
        conns   = np.array([conn_by_subj[s]    for s in subs])
        
        # compute Spearman correlation
        r, p = spearmanr(lengths, conns)
        
        # fit least‐squares line
        m, b = np.polyfit(lengths, conns, 1)
        xs = np.array([lengths.min(), lengths.max()])
        
        # plot
        plt.figure(figsize=(4, 3), dpi=150)
        plt.scatter(lengths, conns, alpha=0.7, edgecolor='k', linewidth=0.3)
        plt.plot(xs, m*xs + b, '--', label=f'fit: y={m:.3f}x+{b:.2f}')
        plt.title(f"{condition_name} — {band}\n"
                  f"Spearman r={r:.2f}, p={p:.3f}")
        plt.xlabel("Recording length (s)")
        plt.ylabel("Mean connectivity")
        plt.legend(fontsize='small', frameon=False)
        plt.tight_layout()
        plt.show()

# Usage for your two conditions:

plot_length_vs_mean_conn(global_connectivity_ECR, duration_dict_ECR, 'ECR')
plot_length_vs_mean_conn(global_connectivity_SST, duration_dict_SST, 'SST')


#   global_connectivity_ECR, global_connectivity_SST
#   duration_dict_ECR,    duration_dict_SST

print("ECR – mean conn vs length:")
check_length_vs_global(global_connectivity_ECR, duration_dict_ECR, method='pearson')

print("\nSST – mean conn vs length:")
check_length_vs_global(global_connectivity_SST, duration_dict_SST, method='pearson')
'''




# =============================================================================
# Paired edgewise t-tests with BONFERRONI correction between two groups
# =============================================================================

# =============================================================================
# option 1: on the full matrices
# =============================================================================

#%% PAIRED T TEST: PERFORMS TWO SIDED T TEST AT EACH EDGE FOR ALL FREQUENCY BANDS (! DOESN'T REGRESS THE MEAN OUT)
#RETURNS results: dict {freq_band: { 'significant': 2D bool array, 't_values': 2D float array, 'p_values': 2D float array}}
# t values matrix only contain t value for edges that pass significance. 


import numpy as np
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from FC.statistics_f import paired_edgewise_t_tests

# =============================================================================
# Paired edgewise t-tests with BONFERRONI correction between two groups
# =============================================================================
# After loading and z-transforming ECR and SST data:
# Perform paired edgewise t-tests between ECR and SST groups

paired_results_ECR_SST = paired_edgewise_t_tests(all_corrs_SST_z, all_corrs_ECR_z, correction='bonferroni', alpha=0.05)

# Access results for a specific band, e.g. 'beta' AND VISUALIZE:

plot_circular_graph_better(paired_results_ECR_SST['theta']['t_values'], roi_label, network_labels, title="SST - ECR: Theta Band", n_lines=19, colormap='Reds_r' , vmin = -6, vmax = -4)
plot_circular_graph_better(paired_results_ECR_SST['beta']['t_values'], roi_label, network_labels, title="SST - ECR: Beta Band", n_lines=34, colormap='Reds_r', vmin = -6, vmax = -4)
plot_circular_graph_better(paired_results_ECR_SST['alpha']['t_values'], roi_label, network_labels, title="SST - ECR: Alpha Band", n_lines=100, colormap='Reds_r', vmin = -6, vmax = -4)


# I see a quite global effect. so I want to check for significant differences in the mean connectivity -> one per subject in each frequency band
#and make plots 
from FC.statistics_f import global_connectivity


global_connectivity_ECR = {band: global_connectivity(all_corrs_ECR_z, band) for band in frequency_bands.keys()}
global_connectivity_SST = {band: global_connectivity(all_corrs_SST_z, band) for band in frequency_bands.keys()}

 #%%
# Extract frequency bands
bands = list(frequency_bands.keys())

# Sort subject IDs to ensure matching order in both groups
common_subjects = sorted(set(global_connectivity_ECR[bands[0]].keys()) & set(global_connectivity_SST[bands[0]].keys()))

# Prepare data
ecr_data = {band: [global_connectivity_ECR[band][subj] for subj in common_subjects] for band in bands}
sst_data = {band: [global_connectivity_SST[band][subj] for subj in common_subjects] for band in bands}

# Perform paired t-tests and store p-values
p_values = {}
for band in bands:
    t_stat, p_val = ttest_rel(sst_data[band], ecr_data[band])
    p_values[band] = p_val

# Bonferroni correction on p-values
from statsmodels.stats.multitest import multipletests
corrected_p_values = multipletests(list(p_values.values()), method='bonferroni')[1]

# Plot
plt.figure(figsize=(4, 3), dpi=450)

for i, band in enumerate(bands):
    x_positions = [i - 0.25, i + 0.25]  # Offset for group separation
    data_ecr = ecr_data[band]
    data_sst = sst_data[band]

    box_width = 0.25
    # Boxplots with distinct colors for ECR and SST
    bp = plt.boxplot([data_ecr, data_sst],
                     positions=x_positions,
                     widths=box_width,
                     patch_artist=True,
                     showfliers=False,
                     boxprops=dict(color='black', linewidth=0.6),  # Thinner black edge
                     medianprops=dict(color='black', linewidth=0.6),
                     whiskerprops=dict(color='black', linewidth=0.6),
                     capprops=dict(color='black', linewidth=0.6))

    # Explicitly define box colors for ECR and SST
    ECR_color = 'gray'       # ECR box color
    SST_color = '#EE8E90'    # SST box color
    for patch, color in zip(bp['boxes'], [ECR_color, SST_color]):
        patch.set_facecolor(color)
    x_positions = [i - 0.20 + box_width/2, i + 0.20 - box_width/2]
    # Add individual data points
    for j in range(len(common_subjects)):
        if data_sst[j] > data_ecr[j]:
            plt.plot(x_positions, [data_ecr[j], data_sst[j]],
                     linestyle='-', color='gray',            # Line color
                        marker='o', markerfacecolor='gray',    # Point fill color
                        markeredgecolor='gray',                # Point edge color
                        alpha=0.5, linewidth=0.2, markersize=1)
        else:
            plt.plot(x_positions, [data_ecr[j], data_sst[j]],
                    linestyle='-', color='red',            # Line color
                    marker='o', markerfacecolor='gray',    # Point fill color
                    markeredgecolor='gray',                # Point edge color
                    alpha=0.5, linewidth=0.2, markersize=1)

    # Add star significance annotation based on corrected p-value
    corrected_p = corrected_p_values[i]
    if corrected_p < 0.001:
        star = '***'
    elif corrected_p < 0.01:
        star = '**'
    elif corrected_p < 0.05:
        star = '*'
    else:
        star = 'ns'
    plt.text(i, np.max(data_ecr + data_sst) + 0.01, star, ha='center', fontsize=10)

# Customize x-axis
plt.xticks(range(len(bands)), bands)
plt.ylabel("Global Connectivity")
plt.ylim(top=0.39)
plt.title("ECR - SST - Mean OPEC ")
plt.tight_layout()
plt.show()


#%%
#BECAUSE THERE IS A SIGNIFICANT GLOBAL EFFECT -> average (global) CONNECTIVITY IS LOWER IN SST with significance in alpha, beta and gamma 
# I'm testing the hypothesis: Does this particular edge change differently between conditions than the subject’s overall connectivity change
#PAIRED T TEST: PERFORMS TWO SIDED T TEST ON THE RESIDUALS AFTER SUBTRACTING MEAN PER SUBJECT CONNECTIVITY AT EACH EDGE 


# =============================================================================
# Paired edgewise t-tests with FDR correction between two groups
# =============================================================================
# After loading and z-transforming ECR and SST data:
# Perform paired edgewise t-tests between ECR and SST groups

correction = 'bonferroni' #fdr_bh / 'bonferroni'
paired_results_ECR_SST_nomean = paired_edgewise_t_tests_norm_mean(all_corrs_SST_z, all_corrs_ECR_z, correction=correction, alpha=0.05)


#%%
#VISUALIZATION 
import matplotlib as mpl
band = 'alpha'

mpl.rcParams['font.family']    = 'sans serif'
mpl.rcParams['font.serif']     = ['Helvetica Neue']   # fallback list
mpl.rcParams['font.size']      = 8

#circular graph


#plot only significant t values: 
sig_t_values = paired_results_ECR_SST_nomean[band]['t_values'] * paired_results_ECR_SST_nomean[band]['significant']
n_lines = np.sum(np.abs(sig_t_values>0)//2)
vmax = np.max(np.abs(sig_t_values))
vmin = -vmax
plot_roi_names = True #if True, will plot all roi names in circular plot, otherwise will plot only network names
plot_circular_graph_better(sig_t_values,
                            roi_label, 
                            network_labels, 
                            title=f"SST - ECR: {band} Band", 
                            n_lines=n_lines, 
                            colormap='bwr', 
                            vmin = vmin, 
                            vmax = vmax, 
                            plot_roi_names = plot_roi_names)

mpl.rcParams['font.family']    = 'sans serif'
mpl.rcParams['font.serif']     = ['Helvetica Neue']   # fallback list
mpl.rcParams['font.size']      = 8

json_path = './data/fsaverage_polygons_yeo7.json' #load polygons from precomputed json file 
polygons = load_polygons_from_json(json_path)
plot_flatmap_connectivity(polygons, sig_t_values, roi_label_map, plot_ROI_names = False)

#TODO Boxplots

#For alpha and fdr correction, many significant edges, and many coming from same regions
# looks a lot like ghost interaction (Palva ) 
# could be interesting to cluster using method to account for ghost interactions and indentify main

#%%
# =============================================================================
# option 2: on the reduced matrices
# =============================================================================
# ——— load your original labels ———
# from your roi_labels.py:
#   network_labels: list of 100 entries like ['C','C','C',...]
#   roi_label:         list of 100 entries like ['C_Cing1-LH',...]
from roi_labels import network_labels as base_network_labels, roi_label, reduce_all_conn_dicts


# ——— build extended 14-network labels: Yeo7 × {LH,RH} ———
extended_network_labels = []
for net, roi in zip(base_network_labels, roi_label):
    hemi = roi.split('-')[-1]               # 'LH' or 'RH'
    extended_network_labels.append(f"{net}_{hemi}")

#compute reduced matrices for each subject
reduced_ecr, net_names = reduce_all_conn_dicts(all_corrs_ECR_z,
                                               extended_network_labels)
reduced_sst, _       = reduce_all_conn_dicts(all_corrs_SST_z,
                                               extended_network_labels)
#apply t test on each edge 
correction = 'fdr_bh'
paired_reduced_ECR_SST_nomean = paired_edgewise_t_tests_norm_mean(reduced_sst, reduced_ecr, correction=correction, alpha=0.05)

#%% VISUALIZATION

band = 'alpha'
t_map = paired_reduced_ECR_SST_nomean[band]['t_values']
p_map = paired_reduced_ECR_SST_nomean[band]['p_values']
h_map = paired_reduced_ECR_SST_nomean[band]['significant']

plot_cNBS(t_map, p_map, h_map, net_names, band, alpha = 0.05)

# %%
