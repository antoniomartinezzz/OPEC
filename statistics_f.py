#%%
from config import PROJECT_FOLDER
project_path = PROJECT_FOLDER
import sys
import matplotlib.pyplot as plt
import mne
import os
import seaborn as sns
import scipy.stats as stats
import numpy as np
from FC.roi_labels import network_labels, network_labels_form, roi_label
# Additional imports for statistical testing
from scipy.stats import mannwhitneyu, ttest_rel
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm


def median_connectivity_freq_band(all_corrs_group, freq_band):
    all_corrs_freq_band = np.array(list(all_corrs_group[freq_band].values()))[:, :100, :100]
    median_matrix = np.full((100, 100), np.nan)
    for i in range(100):
        for j in range(i + 1, 100):  # Start from i+1 to avoid diagonal and lower triangle
            values =  all_corrs_freq_band[:, i, j]  # values across subjects 
            median = np.median(values)
            median_matrix[i,j] = median
    # Symmetrize the matrix by mirroring upper triangle to lower triangle
    median_matrix = np.where(np.isnan(median_matrix), median_matrix.T, median_matrix)
    np.fill_diagonal(median_matrix, 0)

    return np.array(median_matrix)

def mean_connectivity_freq_band(all_corrs_group, freq_band):
    all_corrs_freq_band = np.array(list(all_corrs_group[freq_band].values()))
    mean_matrix = np.full((100, 100), np.nan)
    for i in range(100):
        for j in range(i + 1, 100):  # Start from i+1 to avoid diagonal and lower triangle
            values =  all_corrs_freq_band[:, i, j]  # values across subjects 
            mean = np.mean(values)
            mean_matrix[i,j] = mean
    # Symmetrize the matrix by mirroring upper triangle to lower triangle
    mean_matrix = np.where(np.isnan(mean_matrix), mean_matrix.T, mean_matrix)
    np.fill_diagonal(mean_matrix, 0)

    return np.array(mean_matrix)

def connectivity_matrix_for_network(median_conn_matrix, network_labels, network: str):
    """
    Returns a connectivity matrix where only connections linked to the given 'network' are preserved.
    This includes both intra-network and inter-network connections involving the specified network.
    All other connections are set to zero.

    Parameters:
    - median_conn_matrix: 2D NumPy array representing the median connectivity matrix.
    - network_labels: List indicating the network to which each ROI belongs.
    - network: The specific network to isolate in the matrix.

    Returns:
    - filtered_matrix: A matrix where only intra- and inter-network connections related to 'network' are preserved.
    """

    # Convert network labels to a NumPy array and find indices of the target network
    network_indices = np.array(network_labels) == network

    # Create a mask: 1 where at least one connection involves the target network
    mask = np.outer(network_indices, np.ones_like(network_indices)) | np.outer(np.ones_like(network_indices), network_indices)

    # Apply mask: Keep only the network-related connections, set others to 0
    filtered_matrix = np.where(mask, median_conn_matrix, 0)

    return filtered_matrix

def within_network_connectivity_per_net(conn_freq_band, network_labels): 
 
    
    unique_networks = np.unique(network_labels)  # Get unique network labels
    per_network_conn_values = {}

    for network in unique_networks: 
        network_indices = np.where(np.array(network_labels) == network)[0]  # Get indices of current network
        matrix = np.array(conn_freq_band)  # Convert to NumPy array
        # Extract submatrix for the network
        submatrix = matrix[np.ix_(network_indices, network_indices)]
        np.fill_diagonal(submatrix, 0)  # Set diagonal values to 0
        connectivity_values = submatrix[np.triu_indices(submatrix.shape[0], k = 1)].tolist()

        per_network_conn_values[network] = connectivity_values
        
    return per_network_conn_values

def inter_network_connectivity_per_net(conn_freq_band, network_labels):
    """
    Computes the inter-network connectivity values for each network.
    For each network, connectivity values are extracted from the connectivity matrix 
    between nodes of that network and nodes of all other networks.
    
    Parameters:
    - mean_conn_freq_band: 2D numpy array with connectivity values for the frequency band.
    - network_labels: List of network labels for each ROI.
    
    Returns:
    - per_network_inter_conn: Dictionary mapping each network label to a list of connectivity values 
      representing connections between nodes in that network and nodes in other networks.
    """
    unique_networks = np.unique(network_labels)
    per_network_inter_conn = {}
    matrix = np.array(conn_freq_band)  # Ensure we have a NumPy array

    for net in unique_networks:
        # Get indices of ROIs in the current network
        net_indices = np.where(np.array(network_labels) == net)[0]
        # Get indices of ROIs NOT in the current network
        non_net_indices = np.where(np.array(network_labels) != net)[0]
        
        # Extract the submatrix corresponding to connections between current network nodes and others
        inter_matrix = matrix[np.ix_(net_indices, non_net_indices)]
        # Flatten the submatrix to get a list of connectivity values
        connectivity_values = inter_matrix.flatten().tolist()
        
        per_network_inter_conn[net] = connectivity_values

    return per_network_inter_conn

def fisher_r_to_z(all_corrs, tol=1e-9):
    """
    Applies the Fisher r→z transform to each subject's connectivity matrix,
    clipping values at ±1-tol to avoid infinities.
    
    Parameters
    ----------
    connectivity_dict : dict
        { subject_id: 2D numpy array of r-values }
    tol : float
        small value to keep r strictly inside (-1, 1)
    
    Returns
    -------
    z_dict : dict
        { subject_id: 2D numpy array of z-values }
    """
    all_corrs_z = {}
    for frequency in all_corrs.keys():
         
        z_dict = {}
        for subj, mat in all_corrs[frequency].items():
            # clip into (-1 + tol, 1 - tol)
            mat_clipped = np.clip(mat, -1 + tol, 1 - tol)
            # apply Fisher r->z
            z_dict[subj] = np.arctanh(mat_clipped)
        all_corrs_z[frequency] = z_dict

    return all_corrs_z

def extract_subject_id_resilience(file_path):
        filename = os.path.basename(file_path)

        split = filename.split('.')
        subject_id = split[-4]
        return subject_id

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

def global_connectivity(all_corrs_group, freq_band): 
    """
    Computes global connectivity for all subjects, preserving their IDs.

    Parameters:
    - all_corrs_group: Dictionary containing correlation matrices indexed by subject IDs.
    - freq_band: The frequency band of interest.

    Returns:
    - global_conn_dict: Dictionary of global connectivity values indexed by subject IDs.
    """
    global_conn_dict = {}
    
    for subject_id, matrix in all_corrs_group[freq_band].items():
        matrix = np.abs(np.array(matrix))  # Convert to NumPy array if not already
        np.fill_diagonal(matrix, 0)  # Set diagonal to 0
        n_conn = matrix.size - len(matrix)  # Total number of connections (excluding diagonal)
        
        connectivity = np.sum(matrix) / n_conn  # Compute mean connectivity
        global_conn_dict[subject_id] = connectivity

    return global_conn_dict
#
def plot_connectivity_heatmaps(per_freq_matrix, network_labels):
    """
    Plots heatmaps of intra- and inter-network connectivity matrices for each frequency band,
    with individual vmin and vmax scaling for each matrix. The heatmaps are arranged in two rows,
    with the second row centered.

    Parameters:
    - per_freq_matrix: Dictionary where keys are frequency bands and values are network connectivity matrices.
    - network_labels: List where each position indicates the network to which each ROI belongs.
    """

    frequency_bands = list(per_freq_matrix.keys())  # Get frequency bands
    unique_networks = np.unique(network_labels)  # Get unique network names
    n_bands = len(frequency_bands)

    # Define the subplot grid: 3 columns, 2 rows
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi = 300)  

    # Flatten axes for easy iteration, but leave the last one empty for centering
    axes = axes.flatten()

    for i, freq_band in enumerate(frequency_bands):
        ax = axes[i]  # Select subplot
    
        matrix = per_freq_matrix[freq_band]  # Get the connectivity matrix

        # Define vmin and vmax dynamically for each matrix
        vmin, vmax = np.nanmin(matrix), np.nanmax(matrix)
        # Mask upper triangle excluding diagonal
        mask = np.triu_indices_from(matrix, k=1)
        matrix[mask] = np.nan

        # Create heatmap
        sns.heatmap(matrix, annot=False, cmap="Reds", xticklabels=unique_networks,
                yticklabels=unique_networks, square=True, ax=ax, cbar=True, vmin=vmin, vmax=vmax)

        # Add colorbar formatting
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=13)


        # Change x and y axis tick label font sizes
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=13)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=13)

        ax.set_title(f'{freq_band.capitalize()} ', fontsize = 16)  # Set title for each subplot
        
        #ax.set_xlabel('Network')
        #ax.set_ylabel('Network')

    # Remove empty subplot (if any) for centering
    fig.delaxes(axes[-1])  

    plt.suptitle("Intra- and Inter-Network Connectivity Across Frequency Bands", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit titles

    # Show the heatmaps
    plt.show()

def group_level_significant_connectivity(all_corrs_group, alpha=0.05):
    """
    Perform group‐level one‐sample t‐tests on each connection across subjects,
    FDR‐correct the p‐values, and return per‐band mean connectivity matrices
    where only significant connections are retained (others set to NaN).

    For each edge, the test is performed on values centered by subtracting each subject's
    mean connectivity (excluding diagonal), i.e., testing whether the edge's value is
    significantly different from the subject's own mean connectivity, across subjects

    Parameters:
    - all_corrs_group: dict of form {freq_band: {subj_id: 2D connectivity array}}
    - alpha: significance threshold for FDR correction

    Returns:
    - sig_conn: dict {freq_band: 2D array} of group‐mean connectivity with non‐significant entries as NaN
    """
    import numpy as np
    from scipy.stats import ttest_1samp
    from statsmodels.stats.multitest import multipletests

    sig_conn = {}
    for band, subj_dict in all_corrs_group.items():
        # stack subject matrices: shape (n_subj, n_roi, n_roi)
        mats = np.stack(list(subj_dict.values()), axis=0)
        n_subj, n_roi, _ = mats.shape

        # extract upper‐triangle index pairs (excluding diagonal)
        iu, ju = np.triu_indices(n_roi, k=1)
        # collect per‐edge values across subjects: shape (n_subj, n_edges)
        edge_vals = mats[:, iu, ju]

        # compute each subject’s mean connectivity (excluding diagonal) for normalization
        subj_means = np.nanmean(edge_vals, axis=1)
        # subtract subject mean from each edge value to compare to individual baseline
        centered_vals = edge_vals - subj_means[:, np.newaxis]
        # one‐sample t‐test (H0: mean of deviations = 0) for each edge
        tstats, pvals = ttest_1samp(centered_vals, popmean=0.0, axis=0)

        # FDR correction across all edges in this band
        reject, pvals_fdr, _, _ = multipletests(pvals, alpha=alpha, method='fdr_bh')

        # compute group mean connectivity
        mean_conn = np.mean(mats, axis=0)

        # build mask of significant edges
        mask = np.zeros((n_roi, n_roi), dtype=bool)
        mask[iu, ju] = reject
        mask = mask | mask.T  # make symmetric

        # set non‐significant entries to 0, keep diagonal as 0
        sig_mat = np.full((n_roi, n_roi), np.nan)
        sig_mat[mask] = mean_conn[mask]
        sig_conn[band] = sig_mat

    return sig_conn

def compute_intra_inter_tstats(all_corrs_group, network_labels):
    """
    Replicates the Table 3 analysis: compares intra-network vs inter-network connectivity
    for each network and each frequency band, using paired t-tests across subjects.

    Parameters:
    - all_corrs_group: dict with frequency band as key and 3D array (subjects x ROI x ROI) as value
    - network_labels: list of network labels for each ROI

    Returns:
    - results: list of tuples (network, frequency, t_stat, p_value)
    """
    frequencies = list(all_corrs_group.keys())
    unique_networks = np.unique(network_labels)
    results = []

    for freq in frequencies:
        matrices = np.array(list(all_corrs_group[freq].values()))# shape: (n_subjects, n_ROIs, n_ROIs)
        matrices = np.abs(matrices)
        #matrices = all_corrs_group[freq] 
        n_subjects = matrices.shape[0]
        
        for net in unique_networks:
            intra_values = []
            inter_values = []

            for subj in range(n_subjects):
                
                conn_matrix = matrices[subj]
                intra_dict = within_network_connectivity_per_net(conn_matrix, network_labels)
                inter_dict = inter_network_connectivity_per_net(conn_matrix, network_labels)

                # Compute intra-network values
                intra_conn = intra_dict[net]

                # Compute inter-network values
                inter_conn = inter_dict[net]

                # Store subject-level means
                intra_values.append(np.mean(intra_conn))
                inter_values.append(np.mean(inter_conn))

            # Paired t-test across subjects
            t_stat, p_val = ttest_rel(intra_values, inter_values)
            results.append((net, freq, t_stat, p_val))

    return results

def intra_vs_inter_matrix(all_corrs_group, frequency_bands, network_labels): 
    """
    Computes the average intra-network connectivity for each network, ignoring diagonal values
    Computes the average inter network connectivity for each pair of networks
    returns a matrix wherne the upper (lower) triangle is the internetwork connectivity for each pair of networks and
    the diagonal is the intra netwrok connectivity. Both averaged over subjects  

    Parameters:
    - all_corrs_group: Dictionary containing correlation matrices for each frequency band.
    - freq_band: The frequency band of interest.
    - network_labels: List where each position indicates the network to which each ROI belongs.

    Returns:
   
    """
    unique_networks = np.unique(network_labels)  # Get unique network labels
    n_nets = len(unique_networks)
    per_freq_matrix = {}

    for freq_band in frequency_bands: #loop over frequency bands
        
        intra_inter_matrix = intra_inter_matrix  = [[[] for _ in range(n_nets)] for _ in range(n_nets)]
        all_corrs_freq_band = np.array(list(all_corrs_group[freq_band].values())) #(NSUBJECTS, NROI, NROI)

        for s in range(len(all_corrs_freq_band)):  # Loop over subjects
            matrix = all_corrs_freq_band[s]
            for i, net1 in enumerate(unique_networks):
                network_indices = np.where(np.array(network_labels) == net1)[0]  # Get indices of current network
                submatrix = matrix[np.ix_(network_indices, network_indices)]
                #np.fill_diagonal(submatrix, 0)  # Set diagonal values to 0
                #n_conn = submatrix.size - len(submatrix)  # Exclude diagonal elements
                #avg_intra_conn = np.sum(submatrix) / n_conn
                #intra_inter_matrix[i][i].append(avg_intra_conn)

                np.fill_diagonal(submatrix, np.nan)
                intra_inter_matrix[i][i].append(np.nanmean(submatrix))


                for j, net2 in enumerate(unique_networks):
                    if net1 != net2: #non diagonal values -> internetwork connectivity
                        net1_indices = np.where(np.array(network_labels) == net1)[0]
                        net2_indices = np.where(np.array(network_labels) == net2)[0]
                        # Extract inter-network connections
                        inter_net_matrix = matrix[np.ix_(net1_indices, net2_indices)]
                        avg_inter_conn = np.nanmean(inter_net_matrix)
                        intra_inter_matrix[i][j].append(avg_inter_conn)
        
        intra_inter_matrix_average = np.full((n_nets, n_nets), np.nan)

        for i in range(n_nets):
            for j in range(n_nets):
                #if intra_inter_matrix[i][j]:
                intra_inter_matrix_average[i][j] = np.nanmean(intra_inter_matrix[i][j])

        per_freq_matrix[freq_band] =  intra_inter_matrix_average   

    return per_freq_matrix

def paired_edgewise_t_tests(group1_corrs, group2_corrs, alpha=0.05, correction = 'bonferroni'):
    """
    Perform paired t-tests at each ROI-ROI connection between two groups across subjects,
    apply FDR correction per frequency band, and return matrices of significant edges,
    t-values, and corrected p-values.

    Parameters:
    - group1_corrs: dict {freq_band: {subject_id: 2D array}}
    - group2_corrs: dict {freq_band: {subject_id: 2D array}}
    - alpha: significance threshold for FDR correction

    Returns:
    - results: dict {freq_band: {
          'significant': 2D bool array,
          't_values': 2D float array,
          'p_values': 2D float array
      }}
    """
    results = {}
    for band in group1_corrs.keys():
        if band not in group2_corrs:
            continue
        # find subjects present in both groups
        subs1 = set(group1_corrs[band].keys())
        subs2 = set(group2_corrs[band].keys())
        subjects = sorted(list(subs1 & subs2))
        if not subjects:
            continue

        # determine ROI count
        sample_mat = next(iter(group1_corrs[band].values()))
        n_rois = sample_mat.shape[0]
        iu, ju = np.triu_indices(n_rois, k=1)

        # collect raw stats
        p_raw = []
        t_raw = []
        edges = []
        for i, j in zip(iu, ju):
            vals1 = np.array([group1_corrs[band][s][i, j] for s in subjects])
            vals2 = np.array([group2_corrs[band][s][i, j] for s in subjects])
            t_stat, p_val = ttest_rel(vals1, vals2)
            t_raw.append(t_stat)
            p_raw.append(p_val)
            edges.append((i, j))

        reject, p_fdr, _, _ = multipletests(p_raw, alpha=alpha, method=correction)

        # build output matrices
        sig_mat = np.zeros((n_rois, n_rois), dtype=bool)
        t_mat = np.zeros((n_rois, n_rois), dtype=float)
        p_mat = np.ones((n_rois, n_rois), dtype=float)

        for (i, j), rej, pfdr, tstat in zip(edges, reject, p_fdr, t_raw):
            if rej:
                sig_mat[i, j] = sig_mat[j, i] = True
                t_mat[i, j] = t_mat[j, i] = tstat
                p_mat[i, j] = p_mat[j, i] = pfdr

        results[band] = {
            'significant': sig_mat,
            't_values': t_mat,
            'p_values': p_mat
        }

    return results

import numpy as np
import statsmodels.api as sm
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

def paired_edgewise_t_tests_norm_mean(
    group1_corrs, group2_corrs,
    alpha: float = 0.05,
    correction: str = 'bonferroni'
):
    """
    Paired t-test at each ROI-ROI edge, *after* removing each subject’s
    global mean connectivity in each condition.
    
    Parameters:
    - group1_corrs: dict {freq_band: {subject_id: 2D array}}
    - group2_corrs: dict {freq_band: {subject_id: 2D array}}
    - alpha: significance threshold for FDR correction

    Returns:
    - results: dict {freq_band: {
          'significant': 2D bool array,
          't_values': 2D float array,
          'p_values': 2D float array
      }}
    
    """
    results = {}
    for band in group1_corrs:

        # find subjects in both
        subs1 = set(group1_corrs[band])
        subs2 = set(group2_corrs[band])
        subjects = sorted(subs1 & subs2)
        if not subjects:
            continue
        # build 3D arrays: (n_subj, n_rois, n_rois)
        mats1 = np.stack([group1_corrs[band][s] for s in subjects], axis=0)
        mats2 = np.stack([group2_corrs[band][s] for s in subjects], axis=0)

        n_subj, n_rois, _ = mats1.shape
        # indices of unique edges
        iu, ju = np.triu_indices(n_rois, k=1)

        # 1) compute each subject’s global mean in each condition
        mean1 = mats1[:, iu, ju].mean(axis=1)  # shape (n_subj,)
        mean2 = mats2[:, iu, ju].mean(axis=1)  

        # 2) residualize out that global mean
        #    resid[s,i,j] = mats[s,i,j] - mean[s]
        resid1 = mats1 - mean1[:, None, None]
        resid2 = mats2 - mean2[:, None, None]

        # 3) now run paired t-tests on the *residuals*
        p_raw = []
        t_raw = []
        edges = []
        for i, j in zip(iu, ju):
            v1 = resid1[:, i, j]
            v2 = resid2[:, i, j]
            t_stat, p_val = ttest_rel(v1, v2)
            t_raw.append(t_stat)
            p_raw.append(p_val)
            edges.append((i, j))

        # 4) correct across edges
        reject, p_corr, _, _ = multipletests(p_raw, alpha=alpha, method=correction)

        # 5) assemble output matrices
        sig_mat = np.zeros((n_rois, n_rois), dtype=bool)
        t_mat   = np.zeros((n_rois, n_rois), dtype=float)
        p_mat   = np.ones((n_rois, n_rois), dtype=float)

        for (i, j), rej, pc, tstat in zip(edges, reject, p_corr, t_raw):
            if rej:
                sig_mat[i, j] = sig_mat[j, i] = True
            t_mat[i, j]   = t_mat[j, i]   = tstat
            p_mat[i, j]   = p_mat[j, i]   = pc

        results[band] = {
            'significant': sig_mat,
            't_values':    t_mat,
            'p_values':    p_mat
        }

    return results

def intra_net_connectivity(conn_dict, network_labels):
    """
    Compute intra-network connectivity for each network in the reduced connectivity matrices.

    Parameters:
    - reduced_conn_dict: dict mapping freq_band -> dict mapping subj_id -> (C x C) array
    - network_labels: list of network labels

    Returns:
    - intra_net_conn: dict mapping freq_band -> dict mapping network_label -> list of intra-network connectivity values
    """
    intra_net_conn = {}
    unique_nets = np.unique(network_labels)
    
    for band, subj_dict in conn_dict.items():
        intra_net_conn[band] = {}
        for sid, conn_matrix in subj_dict.items():
            intra_net_conn[band][sid] = {}
            for net in unique_nets:
                net_indices = np.where(np.array(network_labels) == net)[0]
                submatrix = conn_matrix[net_indices][:, net_indices]
                np.fill_diagonal(submatrix, np.nan)  # Set diagonal to NaN
                intra_net_conn[band][sid][net] = np.nanmean(submatrix)  # Compute mean of the submatrix

    return intra_net_conn



from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import pandas as pd

def correlate_ARSQ_with_network_edges(
    reduced_conn_dict: dict,
    resilience_metadata: pd.DataFrame,
    network_names: list,
    method: str = 'spearman',
    resting_state_dimension: str = 'Discontinuity of Mind',
    correction_method: str = 'fdr_bh', 
    permuations = 5000
) -> dict:
    """
    Parameters
    ----------
    reduced_conn_dict : dict
        freq_band -> { subject_id: (C x C) np.ndarray }
    resilience_metadata : pd.DataFrame
        must contain columns ['subject_id', resting_state_dimension]
    network_names : list of str
        length-C list, order of rows/cols in each matrix
    method : {'pearson','spearman'}
    correction_method : any method string accepted by statsmodels.stats.multitest.multipletests

    Returns
    -------
    results : dict
        freq_band -> pd.DataFrame with columns
        ['net1','net2','r','r_abs',
         'p_param','p_param_corrected','reject_param',
         'p_perm','p_perm_corrected','reject_perm']
        and index 0…(C*(C-1)/2−1) over all unique i<j pairs
    """
    # choose correlation function
    if method == 'pearson':
        corrfunc = pearsonr
    elif method == 'spearman':
        corrfunc = spearmanr
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")

    # pull out the resting-state score series, indexed by subject_id
    meta = resilience_metadata.set_index('subject_id')[resting_state_dimension]

    results = {}
    C = len(network_names)
    pairs = [(i, j) for i in range(C) for j in range(i+1, C)]

    for band, subj_dict in reduced_conn_dict.items():
        # find subjects present in both connectivity and metadata
        subj_ids = sorted(set(subj_dict.keys()) & set(meta.index))
        if not subj_ids:
            raise ValueError(f"No matching subjects for band {band}")

        # stack into array (n_subj × C × C)
        mats = np.stack([subj_dict[sid] for sid in subj_ids], axis=0)
        # get y in the same order
        y = meta.loc[subj_ids].values

        # permutation-test statistic uses the same corrfunc
        def statistic(x):
            return corrfunc(x, y)[0]

        rs, ps_param, ps_perm = [], [], []
        for i, j in tqdm(pairs):
            x = mats[:, i, j]
            # parametric test
            r, p = corrfunc(x, y)
            rs.append(r)
            ps_param.append(p)
            # permutation test
            perm_res = stats.permutation_test(
                (x,),
                statistic,
                permutation_type='pairings',
                n_resamples=permuations
            )
            ps_perm.append(perm_res.pvalue)

        # correct parametric p-values
        rej_param, p_param_corr, _, _ = multipletests(
            ps_param, method=correction_method
        )
        # correct permutation p-values
        rej_perm, p_perm_corr, _, _ = multipletests(
            ps_perm, method=correction_method
        )

        # assemble results DataFrame
        df = pd.DataFrame({
            'net1':                [network_names[i] for i, j in pairs],
            'net2':                [network_names[j] for i, j in pairs],
            'r':                   rs,
            'r_abs':               np.abs(rs),
            'p_param':             ps_param,
            'p_param_corrected':   p_param_corr,
            'reject_param':        rej_param,
            'p_perm':              ps_perm,
            'p_perm_corrected':    p_perm_corr,
            'reject_perm':         rej_perm,
        })
        results[band] = df

    return results


def correlate_ARSQ_with_network_edges_norm_mean(
    reduced_conn_dict: dict,
    resilience_metadata: pd.DataFrame,
    network_names: list,
    method: str = 'spearman',
    resting_state_dimension: str = 'Discontinuity of Mind',
    correction_method: str = 'fdr_bh',
    permutations = 5000
) -> dict:
    """
    Same as before, but removes the subject's mean connectivity
    from every edge (so global shifts don't dominate).
    """
    # choose correlation function
    if method == 'pearson':
        corrfunc = pearsonr
    elif method == 'spearman':
        corrfunc = spearmanr
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")

    # pull out the resting-state score series, indexed by subject_id
    meta = resilience_metadata.set_index('subject_id')[resting_state_dimension]

    results = {}
    C = len(network_names)
    # list of unique edges
    pairs = [(i, j) for i in range(C) for j in range(i+1, C)]
    # mask for upper‐triangle to compute global mean
    ut_mask = np.triu(np.ones((C, C), bool), k=1)

    for band, subj_dict in reduced_conn_dict.items():
        # 1) select subjects present in both
        subj_ids = sorted(set(subj_dict.keys()) & set(meta.index))
        if not subj_ids:
            raise ValueError(f"No matching subjects for band {band}")

        # 2) stack into array (n_subj × C × C)
        mats = np.stack([subj_dict[sid] for sid in subj_ids], axis=0)

        # 3) compute each subject's global mean connectivity
        mean_conn = mats[:, ut_mask].mean(axis=1)  # shape (n_subj,)

        # 4) residualize *every* edge on mean_conn
        X = sm.add_constant(mean_conn)  # design matrix: [1, global_mean]
        resid_mats = np.zeros_like(mats)
        for i, j in pairs:
            y_edge = mats[:, i, j]
            resid = sm.OLS(y_edge, X).fit().resid
            resid_mats[:, i, j] = resid_mats[:, j, i] = resid
        mats = resid_mats  # overwrite with residualized data

        # 5) pull out y (the RS scores) in the same order
        y = meta.loc[subj_ids].values

        # 6) edge‐wise correlation + permutation
        rs, ps_param, ps_perm = [], [], []
        def statistic(x):
            return corrfunc(x, y)[0]

        for i, j in tqdm(pairs, desc=f"Band={band}"):
            x = mats[:, i, j]
            r, p = corrfunc(x, y)
            rs.append(r)
            ps_param.append(p)
            perm_res = stats.permutation_test(
                (x,), statistic,
                permutation_type='pairings',
                n_resamples=permutations
            )
            ps_perm.append(perm_res.pvalue)

        # 7) correct parametric & permutation p‐values
        rej_param, p_param_corr, _, _ = multipletests(ps_param, method=correction_method)
        rej_perm,  p_perm_corr,  _, _ = multipletests(ps_perm,  method=correction_method)

        # 8) build output DataFrame
        df = pd.DataFrame({
            'net1':              [network_names[i] for i, j in pairs],
            'net2':              [network_names[j] for i, j in pairs],
            'r':                 rs,
            'r_abs':             np.abs(rs),
            'p_param':           ps_param,
            'p_param_corrected': p_param_corr,
            'reject_param':      rej_param,
            'p_perm':            ps_perm,
            'p_perm_corrected':  p_perm_corr,
            'reject_perm':       rej_perm,
        })
        results[band] = df

    return results

