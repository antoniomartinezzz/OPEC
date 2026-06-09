#%%
from config import PROJECT_FOLDER
project_path = PROJECT_FOLDER
#add nbt directory to path
import sys
import matplotlib.pyplot as plt
import os
#import seaborn as sns
import numpy as np
from FC.roi_labels import  roi_label
# Additional imports for statistical testing
from scipy.stats import mannwhitneyu
from FC.statistics_f import fisher_r_to_z, correlate_ARSQ_with_network_edges, correlate_ARSQ_with_network_edges_norm_mean
from FC.visualization_FC import plot_cNBS
import numpy as np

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

from FC.statistics_f import global_connectivity


global_connectivity_ECR = {band: global_connectivity(all_corrs_ECR_z, band) for band in frequency_bands.keys()}
global_connectivity_SST = {band: global_connectivity(all_corrs_SST_z, band) for band in frequency_bands.keys()}



#%% ========= LOAD RESILIENCE METADATA ============
import pandas as pd

# Read the CSV file
resilience_metadata = pd.read_csv(os.path.join(project_path, 'resilience/metadata_Resilience.csv'))

# Filter the DataFrame to include only the relevant columns
resilience_metadata = resilience_metadata[['eeg_filename', 
                                           'subject_id', 
                                           'age',
                                           'condition', 
                                           'age', 
                                           'gender', 
                                           'Discontinuity of Mind', 
                                           'Theory of Mind'
                                           ,'Self',
                                           'Planning',
                                           'Sleepiness',
                                           'Comfort',
                                           'Somatic Awareness',
                                           'Health Concern',
                                           'Visual Thought',
                                           'Verbal Thought']]



#%% Compute reduced matrices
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


# %%Histograms for rs-dimemsioms across ECR

condition = 'ECR' #SST, ...
resilience_metadata_ecr = resilience_metadata[resilience_metadata['condition'] == 'ECR']
rs_dimensions = ['Discontinuity of Mind', 'Theory of Mind', 'Self', 'Planning', 'Sleepiness', 'Somatic Awareness', 'Health Concern', 'Visual Thought']

for rs_state in rs_dimensions:
    resilience_metadata_ecr = resilience_metadata[resilience_metadata['condition'] == 'ECR']

    #check distribution (histogram) of 'Discontinuity of Mind' in ECR group:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(3, 3))
    plt.hist(resilience_metadata_ecr[rs_state], bins=30, color='blue', alpha=0.7)
    plt.title(f'{rs_state} (ECR Group)')
    plt.xlabel(rs_state)
    plt.ylabel('Frequency')
    plt.show()

    #check for normality wiht shapiro-wilk test
    from scipy.stats import shapiro     
    # Perform Shapiro-Wilk test for normality
    stat, p_value = shapiro(resilience_metadata_ecr[rs_state])
    print(f"Shapiro-Wilk Test Statistic: {stat}")
    print(f"p-value: {p_value}")


#%%
from scipy.stats import shapiro    
frequency_bands_corr = ['delta','theta', 'alpha', 'beta', 'gamma']

#check for normality at each edge of extended network
#iterate over frequency bands
for band in frequency_bands_corr:
    #get the connectivity values for the current frequency band
    reduced_ecr_band_list = np.array(list(reduced_ecr[band].values()))
    reduced_sst_band_list = np.array(list(reduced_sst[band].values()))
    #iterate over the connectivity matrices (upper triangular part) 
    ecr_counter = 0
    sst_counter = 0
    for i in range(len(net_names)):
        for j in range(i+1, len(net_names)): #upper triangle
            # Get the connectivity values for the current edge
            conn_values_ecr = reduced_ecr_band_list[:, i, j]
            conn_values_sst = reduced_sst_band_list[:, i, j]

            # Perform Shapiro-Wilk test for normality
            stat_ecr, p_value_ecr = shapiro(conn_values_ecr)
            stat_sst, p_value_sst = shapiro(conn_values_sst)
      
            if p_value_ecr < 0.05:
                ecr_counter += 1
            if p_value_sst < 0.05:
                sst_counter += 1
    #print proportion normal edges
    print(f"Frequency Band: {band}")
    print(f"ECR Proportion Normal Edges: {ecr_counter / (len(net_names) * (len(net_names) - 1) / 2):.2f}")
    print(f"SST Proportion Normal Edges: {sst_counter / (len(net_names) * (len(net_names) - 1) / 2):.2f}")


#%% Correlation of ARSQ dimensions with edges of the reduced matrix 

#1) Choose ARSQ dimensions to correlate
dimensions_to_test = ['Discontinuity of Mind', 'Theory of Mind', 'Self', 'Planning', 'Sleepiness', 'Somatic Awareness']

#2) Choose correlation method
corr_method = 'spearman'
permutations = 1 #change, using just 1 now for speed 

for dim in dimensions_to_test:
    corrs_ecr = correlate_ARSQ_with_network_edges(
        reduced_ecr,
        resilience_metadata_ecr,
        net_names,
        method='pearson',
        correction_method='fdr_bh',
        resting_state_dimension=dim, 
        permuations = 1
    )
    # Export all frequency bands to separate CSV files
    output_dir = os.path.join(project_path, 'resilience/7.resilience_OPEC_ECR_corr_' + dim)
    os.makedirs(output_dir, exist_ok=True)
    for band, df in corrs_ecr.items():
        output_path = os.path.join(output_dir, f'{band}.csv')
        df.to_csv(output_path, index=False)

#%%
def create_matrices_from_correlation_csv(csv_path, network_names):
    """
    Creates t-value and p-value matrices from correlation CSV results

    Parameters:
    -----------
    csv_path : str
        Path to CSV file containing correlation results

    Returns:
    --------
    t_map : ndarray
        Matrix of correlation coefficients (t-values)
    p_map : ndarray
        Matrix of p-values
    """
    df = pd.read_csv(csv_path)
    n_nets = len(network_names)

    t_map = np.zeros((n_nets, n_nets))
    p_map = np.zeros((n_nets, n_nets))

    for _, row in df.iterrows():
        i = network_names.index(row['net1'])
        j = network_names.index(row['net2'])
        t_map[i, j] = row['r']
        t_map[j, i] = row['r']
        p_map[i, j] = row['p_perm']
        p_map[j, i] = row['p_perm']

    return t_map, p_map

# ========== Example usage ==========

freq_band = 'gamma'
dim = 'Sleepiness'

csv_file = os.path.join(
    project_path,
    f'resilience/7.resilience_OPEC_ECR_corr_{dim}/{freq_band}.csv')

# Replace net_names with your list of network labels
t_matrix, p_matrix = create_matrices_from_correlation_csv(csv_file, net_names)

# Create significance mask (choose your alpha or R threshold)
alpha = 0.1
R = 0.20

h_map = p_matrix < alpha
# Alternatively: 
h_map = np.abs(t_matrix) > R

# Plot
plot_cNBS(t_matrix, p_matrix, h_map, net_names, freq_band, alpha=0.05)


#plot scatter plot of edges with the highest effects.
#%%
def plot_top_edge_relationships(
    reduced_conn_dict,
    metadata,
    network_names,
    corr_df,
    band,
    rs_dimension,
    top_n=5
):
    """
    Plot scatter plots for the top edges with highest effect sizes (correlation)
    between reduced connectivity edges and resting-state dimension scores.

    Parameters:
    -----------
    reduced_conn_dict : dict
        {freq_band: {subject_id: C x C np.ndarray}}
    metadata : pandas.DataFrame
        Must contain columns ['subject_id', rs_dimension]
    network_names : list of str
        List of network labels in the correct matrix order
    corr_df : pandas.DataFrame
        Correlation results for this band with columns ['net1','net2','r','r_abs','p_perm']
    band : str
        Frequency band key to select from reduced_conn_dict
    rs_dimension : str
        Column name in metadata for the resting-state dimension
    top_n : int
        Number of top edges to plot
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # Select top edges by absolute correlation
    df_top = corr_df.sort_values('r_abs', ascending=False).head(top_n)

    # Determine common subjects
    subj_ids = sorted(set(reduced_conn_dict[band].keys()) & set(metadata['subject_id']))
    # Stack connectivity matrices into array (n_subjects x C x C)
    mats = np.stack([reduced_conn_dict[band][sid] for sid in subj_ids], axis=0)
    # Extract rs_dimension values in the same order
    x = metadata.set_index('subject_id').loc[subj_ids, rs_dimension].values

    for _, row in df_top.iterrows():
        net1, net2 = row['net1'], row['net2']
        i = network_names.index(net1)
        j = network_names.index(net2)
        y = mats[:, i, j]
        plt.figure(figsize=(4, 4))
        plt.scatter(x, y, alpha=0.7)
        plt.xlabel(rs_dimension)
        plt.ylabel(f"{net1}-{net2} connectivity")
        plt.title(f"{band}: {net1}-{net2} r={row['r']:.2f}, p={row['p_perm']:.3f}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

def load_correlation_df(project_path, group, dimension, band):
    """
    Load correlation DataFrame for a given group, dimension, and frequency band.

    Parameters:
    -----------
    project_path : str
    group : str
        Either 'ECR' or 'SST'
    dimension : str
        ARSQ dimension name (e.g. 'Sleepiness')
    band : str
        Frequency band key (e.g. 'gamma')

    Returns:
    --------
    pandas.DataFrame
    """
    import os
    import pandas as pd

    dir_path = os.path.join(
        project_path,
        f'resilience/7.resilience_OPEC_{group}_corr_{dimension}'
    )
    csv_path = os.path.join(dir_path, f'{band}.csv')
    return pd.read_csv(csv_path)

# Example usage:
band = 'gamma'
dim = 'Self'
# Load correlation DataFrame for this band
corr_df = load_correlation_df(project_path, 'ECR', dim, band)
# Plot the top edges
plot_top_edge_relationships(
    reduced_ecr,
    resilience_metadata_ecr,
    net_names,
    corr_df,
    band,
    dim,
    top_n=5
)


# %% After inspecting the correlation and doing the NBS, I notice again quite global effects -> the correlation are in their huge majority either 
#negative or positive for a given dimension, 
#I want to test: Is there a relationship between the part of this edge’s connectivity that cannot be explained by the subject’s overall connectivity level, and the resting-state score?
# so applying a partial correlation by first regressing out the effect of the golbal mean from each edge
#Test whether the remaining (residual) fluctuations at that edge still track the ARSQ dimension.
#essentially, controlling for global mean connectivity by regressing it out edge-by-edge.

#1) Choose ARSQ dimensions to correlate
dimensions_to_test = ['Discontinuity of Mind', 'Theory of Mind', 'Self', 'Planning', 'Sleepiness', 'Somatic Awareness']

#2) Choose correlation method
corr_method = 'spearman'
permutations = 1 #change, using just 1 now for speed 

for dim in dimensions_to_test:
    corrs_ecr = correlate_ARSQ_with_network_edges_norm_mean(
        reduced_ecr,
        resilience_metadata_ecr,
        net_names,
        method=corr_method,
        correction_method='fdr_bh',
        resting_state_dimension=dim, 
        permutations = 1
    )
    # Export all frequency bands to separate CSV files
    output_dir = os.path.join(project_path, 'resilience/7.resilience_OPEC_no_mean_ECR_corr_' + dim)
    os.makedirs(output_dir, exist_ok=True)
    for band, df in corrs_ecr.items():
        output_path = os.path.join(output_dir, f'{band}.csv')
        df.to_csv(output_path, index=False)



#%%
# ========== Example usage ==========

freq_band = 'alpha'
dim = 'Self'

csv_file = os.path.join(
    project_path,
    f'resilience/7.resilience_OPEC_no_mean_ECR_corr_{dim}/{freq_band}.csv')

# Replace net_names with your list of network labels
r_matrix, p_matrix = create_matrices_from_correlation_csv(csv_file, net_names)

# Create significance mask (choose your alpha or R threshold)
alpha = 0.1
R = 0.05

h_map = p_matrix < alpha
# Alternatively: 
h_map = np.abs(r_matrix) > R

# Plot
plot_cNBS(r_matrix, p_matrix, h_map, net_names, freq_band, alpha=0.05)


# %%
