
################################################################################################
# ################################################################################################
# ##### REORGANIZATION OF THIS FILE IN PROGRESS!!
################################################################################################
################################################################################################

import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
import h5py
import pickle
import glob
from nilearn.connectome import ConnectivityMeasure
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import zscore
from matplotlib import patches
from matplotlib.colors import TwoSlopeNorm


################################################################################################
# LOADING
################################################################################################
def load_subject_oinfo(subject : str, session : str, base_dir : str, filename : str ):
    """
    Load O-information for a given subject and session.
    Parameters:
        subject (str): Subject ID (e.g., '008')
        session (str): Session ID (e.g., 'V01')
        base_dir (str): Base directory where O-info files are stored
        aug (int, optional): Augmentation level (e.g., 0, 1, 2) for debugging purpose. If None, loads non-augmented O-info
    Returns:
        np.ndarray: O-information vector for the subject and session, or None if file not found
    """
    oinfo_file = f"{base_dir}/{subject}/{session}/{filename}"
    print(f"Loading O-info from: {oinfo_file}")

    if os.path.exists(oinfo_file):
        with h5py.File(oinfo_file, "r") as f:
            subject_key = f"{subject}"
            Oinfo_single = f[subject_key][:].flatten()
            print(f"  Loaded O-info shape: {Oinfo_single.shape}")
        return Oinfo_single
    return None

def get_timeseries(timeseries_data : dict, subj : str, session_or_group : str, parcellation : int, session_groups : dict=None):
    """
    Return the time series for a single session or a concatenated group of sessions.
    Parameters:
        timeseries_data (dict): Nested dictionary with structure {subject: {session_parcellation: timeseries_array}}
        subj (str): Subject ID (e.g., '008')
        session_or_group (str): Session ID (e.g., 'V01') or group ID (e.g., 'G1_V01-V03')
        parcellation (int): Number of brain regions in the parcellation (e.g., 200)
        session_groups (dict, optional): Dictionary mapping group IDs to lists of session IDs (e.g., {'G1_V01-V03': ['V01', 'V02', 'V03']})
    Returns:
        np.ndarray: Time series array of shape (n_timepoints, parcellation) for the specified session or group, or None if not found
    """
    # GROUP OF SESSIONS
    if session_or_group.startswith("G"):  # Group like 'G1_V01-V03'
        if session_groups is None or session_or_group not in session_groups:
            raise ValueError(f"Session group {session_or_group} not found in SESSION_GROUPS dictionary.")

        session_list = session_groups[session_or_group]
        ts_list = []

        for sess in session_list:
            key = f"{sess}_{parcellation}"
            if key in timeseries_data[subj]:
                ts = timeseries_data[subj][key]
                ts = zscore(ts, axis=0, nan_policy='omit')
                ts_list.append(ts)
            else:
                print(f"Missing {key} for subject {subj}, skipping...")
                continue

        if not ts_list:
            raise ValueError(f"No valid time series found for {subj}, group {session_or_group}")

        # Concatenate along time (axis=0)
        timeseries = np.concatenate(ts_list, axis=0)
        print(f"Concatenated time series for {subj}, {session_or_group}: shape {timeseries.shape}")

    # SINGLE SESSION
    else:
        key = f"{session_or_group}_{parcellation}"
        if key not in timeseries_data[subj]:
            print(f"Missing {key} for subject {subj}, skipping...")
            return None

        timeseries = timeseries_data[subj][key]
        timeseries = zscore(timeseries, axis=0, nan_policy='omit')
        print(f"Loaded single-session time series for {subj}, {session_or_group}: shape {timeseries.shape}")

    timeseries = timeseries[:, :parcellation]  # Select first parcellation regions
    return timeseries


################################################################################################
# LINEAR DOWN-PROJECTION (from triplets to pairs of edges)
################################################################################################

def project_triplets_to_edges(oinfo_matrix : np.ndarray, n_nodes : int):
    """
    Project triplet O-info to edges. Returns one matrix with the mean O-info value for each edge, 
    averaged over all triplets that include that edge. Edges with no valid triplets will be set
    to NaN.
    Parameters:
        oinfo_matrix (np.ndarray): 1D array of O-information values for triplets
        n_nodes (int): Number of nodes in the brain parcellation
    Returns:
        np.ndarray: 2D array of shape (n_nodes, n_nodes) with projected O-information values
    """
    if oinfo_matrix is None:
        return None

    edge_matrix = np.zeros((n_nodes, n_nodes))
    edge_counts = np.zeros((n_nodes, n_nodes))
    triplets = list(combinations(range(n_nodes), 3))
    nan_count = 0
    
    print(f"Projecting {len(oinfo_matrix)} triplets to {n_nodes}×{n_nodes} edge matrix")

    for idx, (i, j, k) in enumerate(triplets[:len(oinfo_matrix)]):
        oinfo_val = oinfo_matrix[idx]

        if np.isnan(oinfo_val):
            nan_count += 1
            continue

        # Add to constituent edges
        edges = [(i, j), (i, k), (j, k)]
        for edge_i, edge_j in edges:
            edge_matrix[edge_i, edge_j] += oinfo_val
            edge_matrix[edge_j, edge_i] += oinfo_val
            edge_counts[edge_i, edge_j] += 1
            edge_counts[edge_j, edge_i] += 1
    
    print(f"Skipped {nan_count} NaN triplets ({nan_count/len(oinfo_matrix)*100:.1f}%)")

    edge_matrix = np.divide(edge_matrix, edge_counts,
                           out=np.full_like(edge_matrix, np.nan),
                           where=edge_counts != 0)
    
    # Count how many edges have no valid triplets
    nan_edges = np.sum(np.isnan(edge_matrix[np.triu_indices(n_nodes, k=1)]))
    total_edges = len(np.triu_indices(n_nodes, k=1)[0])
    print(f"Result: {total_edges - nan_edges}/{total_edges} valid edges ({(total_edges-nan_edges)/total_edges*100:.1f}%)")

    return edge_matrix


def project_triplets_to_edges_sign(oinfo_matrix : np.ndarray, n_nodes : int):
    """
    Project triplet O-info to separate average, positive (redundancy) and negative (synergy)
    edge matrices. 
    Parameters:
        oinfo_matrix (np.ndarray): 1D array of O-information values for triplets
        n_nodes (int): Number of nodes in the brain parcellation
    Returns:
        tuple: (edge_matrix, pos_matrix, neg_matrix) where each is a 2D array of shape 
        (n_nodes, n_nodes) with projected O-information values. pos_matrix contains averages of
        positive O-info values (redundancy), neg_matrix contains averages of negative O-info 
        values (synergy). Edges with no valid triplets will be set to NaN.
    """
    if oinfo_matrix is None:
        return None, None, None

    edge_matrix = np.zeros((n_nodes, n_nodes))
    edge_counts = np.zeros((n_nodes, n_nodes))

    pos_matrix = np.zeros((n_nodes, n_nodes))
    pos_counts = np.zeros((n_nodes, n_nodes))

    neg_matrix = np.zeros((n_nodes, n_nodes))
    neg_counts = np.zeros((n_nodes, n_nodes))

    triplets = list(combinations(range(n_nodes), 3))
        
    for idx, (i, j, k) in enumerate(triplets[:len(oinfo_matrix)]):
        oinfo_val = oinfo_matrix[idx]

        if np.isnan(oinfo_val):
            continue

        edges = [(i, j), (i, k), (j, k)]
        for edge_i, edge_j in edges:
            # Add to overall edge matrix
            edge_matrix[edge_i, edge_j] += oinfo_val
            edge_matrix[edge_j, edge_i] += oinfo_val
            edge_counts[edge_i, edge_j] += 1
            edge_counts[edge_j, edge_i] += 1

            if oinfo_val > 0: # Redundancy
                pos_matrix[edge_i, edge_j] += oinfo_val
                pos_matrix[edge_j, edge_i] += oinfo_val
                pos_counts[edge_i, edge_j] += 1
                pos_counts[edge_j, edge_i] += 1
                ### new for nan => 0
                neg_matrix[edge_i, edge_j] += 0
                neg_matrix[edge_j, edge_i] += 0
                neg_counts[edge_i, edge_j] += 1
                neg_counts[edge_j, edge_i] += 1
            elif oinfo_val < 0: # Synergy
                neg_matrix[edge_i, edge_j] += oinfo_val
                neg_matrix[edge_j, edge_i] += oinfo_val
                neg_counts[edge_i, edge_j] += 1
                neg_counts[edge_j, edge_i] += 1
                #### new for nan => 0
                pos_matrix[edge_i, edge_j] += 0
                pos_matrix[edge_j, edge_i] += 0
                pos_counts[edge_i, edge_j] += 1
                pos_counts[edge_j, edge_i] += 1

    # Average over contributing triplets
    edge_matrix = np.divide(edge_matrix, edge_counts,
                           out=np.full_like(edge_matrix, np.nan), # set edges with no valid triplets to NaN
                           where=edge_counts != 0)
    pos_matrix = np.divide(pos_matrix, pos_counts,
                           out=np.full_like(pos_matrix, np.nan),
                           where=pos_counts != 0)

    neg_matrix = np.divide(neg_matrix, neg_counts,
                           out=np.full_like(neg_matrix, np.nan),
                           where=neg_counts != 0)

    return edge_matrix, pos_matrix, neg_matrix


################################################################################################
# Computation of FC
################################################################################################

def compute_functional_connectivity(timeseries : np.ndarray, method : str ='correlation'):
    """
    Compute functional connectivity.
    Parameters:
        timeseries (np.ndarray): Time series data of shape (n_timepoints, n_regions)
        method (str): Method for computing connectivity (default is 'correlation')
    Returns:
        np.ndarray: Functional connectivity matrix of shape (n_regions, n_regions)
    """
    # Check for zero-variance regions before computing correlation
    region_stds = np.std(timeseries, axis=0)
    zero_var_regions = np.where(region_stds < 1e-12)[0]
    
    if len(zero_var_regions) > 0:
        print(f"Found {len(zero_var_regions)} zero-variance regions: {zero_var_regions}")
        print(f"Zero-var region stds: {region_stds[zero_var_regions]}")
        
        # Create a mask for valid (non-zero-variance) regions
        valid_regions = region_stds >= 1e-12
        n_valid = np.sum(valid_regions)
        n_total = len(region_stds)
        fc_matrix = np.full((timeseries.shape[1], timeseries.shape[1]), np.nan)
        np.fill_diagonal(fc_matrix, 1.0) 

        if n_valid < 2: # too few valid regions to compute FC
            print("Too few valid regions for FC computation")
            return fc_matrix
        
        valid_timeseries = timeseries[:, valid_regions]
        valid_fc = np.corrcoef(valid_timeseries, rowvar=False)
        
        # Fill in valid correlations
        valid_indices = np.where(valid_regions)[0]
        for i, idx_i in enumerate(valid_indices):
            for j, idx_j in enumerate(valid_indices):
                fc_matrix[idx_i, idx_j] = valid_fc[i, j]
        
        # Ensure diagonal is 1 for all regions (even zero-variance ones)
        np.fill_diagonal(fc_matrix, 1.0)
        
    else: # no zero-variance regions
        fc_matrix = np.corrcoef(timeseries, rowvar=False)
    
    return fc_matrix


def analyze_high_vs_low_oinfo(oinfo_projected : np.ndarray, fc_matrix : np.ndarray, percentile : int = 75):
    """
    Analyze correlation between O-info and FC separately for edges with high vs low O-info values.
    Parameters:
        oinfo_projected (np.ndarray): 2D array of projected O-information values for edges  
        fc_matrix (np.ndarray): 2D array of functional connectivity values for edges
        percentile (int): Percentile threshold to define high vs low O-info edges (default is 75)
    """
    print(f"HIGH VS LOW CONNECTIVITY ANALYSIS (>{percentile}th percentile)")
    mask = np.triu(np.ones_like(fc_matrix, dtype=bool), k=1)
    oinfo_edges = oinfo_projected[mask]
    fc_edges = fc_matrix[mask]
    oinfo_threshold = np.percentile(oinfo_edges, percentile)
    high_oinfo_mask = oinfo_edges > oinfo_threshold
    low_oinfo_mask = oinfo_edges <= oinfo_threshold

    # Correlations for high and low O-info edges
    if np.sum(high_oinfo_mask) > 10:
        high_corr, high_p = spearmanr(oinfo_edges[high_oinfo_mask], fc_edges[high_oinfo_mask])
        print(f"High O-info edges (>{oinfo_threshold:.3f}): r={high_corr:.4f}, p={high_p:.4f}, n={np.sum(high_oinfo_mask)}")

    if np.sum(low_oinfo_mask) > 10:
        low_corr, low_p = spearmanr(oinfo_edges[low_oinfo_mask], fc_edges[low_oinfo_mask])
        print(f"Low O-info edges (<={oinfo_threshold:.3f}): r={low_corr:.4f}, p={low_p:.4f}, n={np.sum(low_oinfo_mask)}")




################################################################################################
# Correlations 
################################################################################################

# OK 
# Subjectlevel correlation of FC with Syn and Red
def compute_correlations_all_subjects(sessions : list =['V01', 'V15'], 
                                      parcellation : int =200, 
                                      main_folder : str ='Eva_Semester/Eva_Neurotin'):
    """
    Compute O-info/FC correlations for all subjects across specified sessions.
    Parameters:
        sessions (list): List of session identifiers to analyze (e.g., ['V01', 'V15'])
        parcellation (int): Number of parcels in the parcellation (e.g., 200)
        main_folder (str): Main folder name where data is stored (e.g., 'Eva_Semester/Eva_Neurotin')
    Returns:
        dict: Nested dictionary with correlation results for each session and metric
    """
    print(f"Sessions: {sessions}")
    print(f"Parcellation: {parcellation}")
    
    # Load timeseries data
    data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned'
    timeseries_data = {}
    pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))
    
    for pf in pickle_files:
        subjID = os.path.basename(pf).split('GNV_TC_Schaefer.pkl')[0]
        with open(pf, 'rb') as f:
            timeseries_data[subjID] = pickle.load(f)
    
    # Load utils for bad ROI filtering
    pickle_file = os.path.join(data_out, 'rsfMRI_utils.pkl')
    with open(pickle_file, 'rb') as f:
        rsfMRI_utils = pickle.load(f)
    
    correlation_results = {
    session: {
        'oinfo_all': [],
        'redundancy': [],
        'synergy': []
    } for session in sessions
    }
    correlation_results['subjects_processed'] = []
    correlation_results['subjects_failed'] = []
    
    #Load O-info and Get all available subjects
    base_path = f"/media/RCPNAS/Data/{main_folder}/Results/WP2/Oinfo_Masked/Schaefer_{parcellation}"
    subject_dirs = [d for d in os.listdir(base_path) if d.endswith('GNV')]
    subject_dirs.sort()
        
    for subject_dir in subject_dirs:
        subject_id = subject_dir.replace('GNV', '')  # '008GNV' -> '008'
        print(f"Processing Subject: {subject_id}")
        subject_success = False
        
        for session in sessions:
            print(f"  Processing session: {session}")
            session_key = f"{session}_{parcellation}"
            try:
                # Load timeseries and O-info data
                timeseries = timeseries_data[subject_id][session_key]
                oinfo_file = f"{base_path}/{subject_dir}/{session}/Oinfo_single_masked.hdf5"
                with h5py.File(oinfo_file, "r") as f:
                    subject_key = f"{subject_id}GNV"
                    oinfo_data = f[subject_key][:].flatten()
                                    
                n_nodes = timeseries.shape[1]
                print(f"    Oinfo shape: {oinfo_data.shape}, Timeseries shape: {timeseries.shape}")
                
                edge_matrix, pos_matrix, neg_matrix=project_triplets_to_edges_sign(oinfo_data, n_nodes)
                fc_matrix = compute_functional_connectivity(timeseries)
                
                # Get edge values (only compute on the upper triangular matrix)
                mask = np.triu(np.ones_like(fc_matrix, dtype=bool), k=1)
                oinfo_edges=edge_matrix[mask], 
                red_edges=pos_matrix[mask], 
                syn_edges=neg_matrix[mask]
                fc_edges = fc_matrix[mask]
                
                # # 1. All O-info correlation (not to be used)
                valid_mask = np.isfinite(oinfo_edges) & np.isfinite(fc_edges)
                oinfo_clean = oinfo_edges[valid_mask]
                fc_clean = fc_edges[valid_mask]
                corr_all, _ = pearsonr(oinfo_clean, fc_clean)
                correlation_results[session]['oinfo_all'].append(corr_all)
                
                # 2. Redundancy correlation                
                valid_mask = np.isfinite(red_edges) & np.isfinite(fc_edges)
                red_clean = red_edges[valid_mask]
                fc_clean = fc_edges[valid_mask]
                positive_mask = red_clean > 0
                if np.sum(positive_mask) > 10:
                    corr_pos, _ = pearsonr(red_clean[positive_mask], fc_clean[positive_mask])
                    correlation_results[session]['redundancy'].append(corr_pos)
                else:
                    print(f"Not enough Red edges ({np.sum(positive_mask)})")

                # 3. Synergy correlation
                valid_mask = np.isfinite(syn_edges) & np.isfinite(fc_edges)
                syn_clean = syn_edges[valid_mask]
                fc_clean = fc_edges[valid_mask]
                negative_mask = syn_clean < 0
                if np.sum(negative_mask) > 10:
                    corr_pos, _ = pearsonr(syn_clean[negative_mask], fc_clean[negative_mask])
                    correlation_results[session]['synergy'].append(corr_pos)
                else:
                    print(f"Not enough Syn edges ({np.sum(negative_mask)})")
                subject_success = True
                
            except Exception as e:
                print(f"Error processing {subject_id}/{session}: {e}")
                continue

        if subject_success:
            correlation_results['subjects_processed'].append(subject_id)
        else:
            correlation_results['subjects_failed'].append(subject_id)
    
    print(f"\n{'='*50}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*50}")
    print(f"Successfully processed: {len(correlation_results['subjects_processed'])} subjects")
    print(f"Failed subjects: {len(correlation_results['subjects_failed'])}")
    
    for session in sessions:
        print(f"\n{session} Results:")
        print(f"  Redundancy correlations: {len(correlation_results[session]['redundancy'])}")
        print(f"  Synergy correlations: {len(correlation_results[session]['synergy'])}")    
    return correlation_results


#OK
def save_correlation_results(correlation_results, output_dir):
    """
    Save correlation results to files.
    Parameters
        correlation_results (dict): Nested dictionary with correlation results for each session and metric
        output_dir (str): Directory to save the results (both pickle and CSV summary)
    Returns 
        results_file (str): Path to the saved pickle file with full correlation results
        csv_file (str): Path to the saved CSV summary file with mean/std correlation values
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save pickle file
    results_file = os.path.join(output_dir, 'correlation_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(correlation_results, f)
    print(f" Saved results: {results_file}")
    
    # Save CSV summary
    summary_data = []
    sessions = ['V01', 'V15']
    metrics = ['Oinfo_all', 'Redundancy', 'Synergy']
    metric_labels = ['All O-info', 'Redundancy', 'Synergy']
    
    for session in sessions:
        for metric, label in zip(metrics, metric_labels):
            values = correlation_results[session][metric]
            if len(values) > 0:
                summary_data.append({
                    'session': session,
                    'metric': label,
                    'mean_correlation': np.mean(values),
                    'std_correlation': np.std(values),
                    'min_correlation': np.min(values),
                    'max_correlation': np.max(values),
                    'n_subjects': len(values)
                })
    df_summary = pd.DataFrame(summary_data)
    csv_file = os.path.join(output_dir, 'correlation_summary.csv')
    df_summary.to_csv(csv_file, index=False)
    print(f"Saved summary: {csv_file}")
    
    return results_file, csv_file


# ################################################################################################
# # Comparison of Oinfo with FC
# ################################################################################################

def compare_oinfo_fc_edges(oinfo_projected : np.ndarray, fc_matrix : np.ndarray):
    """
    Compare O-info and FC edges with enhanced NaN handling
    Parameters:
        oinfo_projected (np.ndarray): 2D array of projected O-information values for edges
        fc_matrix (np.ndarray): 2D array of functional connectivity values for edges
    Returns:
        dict: Dictionary containing correlation statistics and counts of valid/invalid edges
    """
    print(f"Comparing matrices - Oinfo: {oinfo_projected.shape}, FC: {fc_matrix.shape}")

    # Upper triangular mask
    mask = np.triu(np.ones((fc_matrix.shape[0], fc_matrix.shape[0]), dtype=bool), k=1)
    oinfo_vec = oinfo_projected[mask]
    fc_vec = fc_matrix[mask]
    print(f"Using upper triangular values (excluding diagonal): {len(oinfo_vec)} edges")

    # Count NaN values in each measure
    oinfo_nan_count = np.sum(np.isnan(oinfo_vec))
    fc_nan_count = np.sum(np.isnan(fc_vec))
    print(f"O-info NaN values: {oinfo_nan_count}/{len(oinfo_vec)} ({oinfo_nan_count/len(oinfo_vec)*100:.1f}%)")
    print(f"FC NaN values: {fc_nan_count}/{len(fc_vec)} ({fc_nan_count/len(fc_vec)*100:.1f}%)")

    # Remove NaN and infinite values from BOTH measures
    valid_mask = np.isfinite(oinfo_vec) & np.isfinite(fc_vec)
    oinfo_vec_clean = oinfo_vec[valid_mask]
    fc_vec_clean = fc_vec[valid_mask]

    removed_values = len(oinfo_vec) - len(oinfo_vec_clean)
    print(f"Removed {removed_values} non-finite pairs ({removed_values/len(oinfo_vec)*100:.1f}%)")
    print(f"Valid edges for correlation: {len(oinfo_vec_clean)}")

    if len(oinfo_vec_clean) < 10:
        print("Warning: Very few valid edges for correlation!")
        if len(oinfo_vec_clean) == 0:
            print(" No valid edges found - cannot compute correlation")
            return None, oinfo_vec_clean, fc_vec_clean

    # Compute statistics for valid data only
    oinfo_std = np.std(oinfo_vec_clean)
    fc_std = np.std(fc_vec_clean)
    print(f"O-info values - mean: {np.mean(oinfo_vec_clean):.6f}, std: {oinfo_std:.6f}")
    print(f"FC values - mean: {np.mean(fc_vec_clean):.6f}, std: {fc_std:.6f}")

    # Check for zero variance (would prevent correlation)
    if oinfo_std < 1e-12:
        print("Warning: O-info has zero variance - correlation undefined")
    if fc_std < 1e-12:
        print("Warning: FC has zero variance - correlation undefined")

    # Compute correlations
    if len(oinfo_vec_clean) > 1 and oinfo_std > 1e-12 and fc_std > 1e-12:
        pearson_r, pearson_p = pearsonr(oinfo_vec_clean, fc_vec_clean)
        spearman_r, spearman_p = spearmanr(oinfo_vec_clean, fc_vec_clean)
    else:
        pearson_r = pearson_p = spearman_r = spearman_p = np.nan
        print(" Cannot compute correlations - insufficient valid data or zero variance")

    correlation_stats = {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'n_points': len(oinfo_vec_clean),
        'n_total_edges': len(oinfo_vec),
        'n_valid_edges': len(oinfo_vec_clean),
        'n_oinfo_nan': oinfo_nan_count,
        'n_fc_nan': fc_nan_count,
        'oinfo_std': oinfo_std,
        'fc_std': fc_std
    }

    return correlation_stats, oinfo_vec_clean, fc_vec_clean




def analyze_oinfo_fc_projections(oinfo_data : np.ndarray, timeseries : np.ndarray, subject_id : str, 
                                 main_folder : str ='Eva_Semester/Eva_Neurotin'):
    """
    Analyze O-info and FC projections for a single subject and session, with enhanced diagnostics.
    Parameters:
        oinfo_data (np.ndarray): 1D array of O-information values for triplets
        timeseries (np.ndarray): 2D array of time series data (n_timepoints, n_regions)
        subject_id (str): Subject identifier for logging purposes
        main_folder (str): Main folder name where data is stored (e.g., 'Eva_Semester/Eva_Neurotin')
    Returns:
        dict: Dictionary containing projected O-info edges, FC matrix, correlation statistics, and diagnostic info
    """

    print(f"=== ANALYZING {subject_id}, ===")
    print(f"Oinfo shape: {oinfo_data.shape}")
    print(f"Timeseries shape: {timeseries.shape}")
    n_nodes = timeseries.shape[1]
    print(f"Number of nodes: {n_nodes}")

    # Check timeseries for issues
    timeseries_nan_count = np.sum(np.isnan(timeseries))
    if timeseries_nan_count > 0:
        print(f"Timeseries contains {timeseries_nan_count} NaN values")
    

    # Check for zero-variance regions
    region_stds = np.std(timeseries, axis=0)
    zero_var_regions = np.sum(region_stds < 1e-12)
    if zero_var_regions > 0:
        print(f"Found {zero_var_regions} zero-variance regions in timeseries")

    print("\n--- EDGE-LEVEL PROJECTION ---")
    oinfos = project_triplets_to_edges_sign(oinfo_data, n_nodes)
    oinfo_edges, pos_matrix, neg_matrix = oinfos

    print(f"Projected Oinfo edges shape: {oinfo_edges.shape}")

    print("\n--- FUNCTIONAL CONNECTIVITY ---")
    fc_matrix = compute_functional_connectivity(timeseries)
    print(f"FC matrix shape: {fc_matrix.shape}")

    print("\n--- EDGE-LEVEL CORRELATIONS ---")
    edge_stats, oinfo_edge_vec, fc_edge_vec = compare_oinfo_fc_edges(
        oinfo_edges, fc_matrix
    )
    print(f"Edge Pearson: r = {edge_stats['pearson_r']:.4f}, p = {edge_stats['pearson_p']:.4e}")
    print(f"Edge Spearman: ρ = {edge_stats['spearman_r']:.4f}, p = {edge_stats['spearman_p']:.4e}")

    output_dir = f"/media/RCPNAS/Data/{main_folder}/Results/WP2/FC_correlation"
    os.makedirs(output_dir, exist_ok=True)

    if edge_stats is not None:
        print(f"Edge Pearson: r = {edge_stats['pearson_r']:.4f}, p = {edge_stats['pearson_p']:.4e}")
        print(f"Edge Spearman: ρ = {edge_stats['spearman_r']:.4f}, p = {edge_stats['spearman_p']:.4e}")
    else:
        print("Could not compute edge correlations")

    return {
        'oinfo_edges': oinfo_edges,
        'fc_matrix': fc_matrix,
        'edge_stats': edge_stats,
        'subject_id': subject_id,
        'n_nodes': n_nodes,
        'timeseries_issues': {
            'nan_count': timeseries_nan_count,
            'zero_var_regions': zero_var_regions
        }
    }
