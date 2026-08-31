import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import jax
import jax.numpy as jnp
import pandas as pd
print(jax.devices())  #Should print CPU

# Standard library imports
import sys
import glob
from pathlib import Path

# Scientific and I/O libraries
import numpy as np
import pickle
import h5py
from itertools import combinations
import tqdm
import seaborn as sns
from matplotlib import rcParams
rcParams["font.family"] = ["DejaVu Serif"]

# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Add utils and related functions
main_folder='Katia_semester/Katia_Neurotin'
utils_dir = f'/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = '/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

from utils_Oinfo.utils_FC_comparison import *
from utils_Oinfo.utils_generic import *


################################################################################################################
# PROCESSING INVOLVED IN MASKING INVALID ROIS
#################################################################################################################

def get_valid_rois(utils : dict, subject_id: str, parcellation: int):
    """
    Get valid ROIs by excluding regions with bad poor coverage (PCx).
    Inputs:
        utils (dict): Dictionary contained in the file rsfMRI_utils.pkl.
        subject_id (str): Identifier for the subject. Format: 'XXXGNV'.
        parcellation (int): Number of parcels in the parcellation.
    Returns:
        valid_indices (np.ndarray): Indices of valid ROIs.
        bad_indices (np.ndarray): Indices of bad ROIs.
    """
    # Get bad coverage indices for this subject and parcellation
    pc_indices = utils.get('PCidx', {})
    
    if subject_id in pc_indices and parcellation in pc_indices[subject_id]:
        bad_indices = pc_indices[subject_id][parcellation]-1  ###TO CONVERT BACK TO MATLAB
        bad_indices = bad_indices.astype(int)
        
        print(f"Subject {subject_id}, parcellation {parcellation}: {len(bad_indices)} bad ROIs")
    else:
        bad_indices = np.array([], dtype=int)
        print(f"Subject {subject_id}, parcellation {parcellation}: No bad ROIs found")
    
    # Create mask for valid ROIs and mask the 19 subcortical regions
    total_rois = parcellation #+ 19
    valid_mask = np.ones(total_rois, dtype=bool)
    
    ##Note: the mask has already the right indexin
    valid_mask[bad_indices] = False
    #valid_mask[-19:] = False  # Mask subcortical regions 

    #valid_indices = np.where(valid_mask)[0]+1
    valid_indices = np.where(valid_mask)[0]

    # bad indices becomes all indices except the valid ones
    bad_indices = np.setdiff1d(np.arange(total_rois), valid_indices)
    print(f"Bad ROI python indices: {bad_indices}")

    return valid_indices, bad_indices



def get_bad_rois_mask(utils : dict, subject_id: str, parcellation: int):
    """
    Get a mask indicating which ROIs have poor coverage (should be NaN)
    Inputs:
        utils (dict): Dictionary contained in the file rsfMRI_utils.pkl.
        subject_id (str): Identifier for the subject. Format: 'XXXGNV'.
        parcellation (int): Number of parcels in the parcellation.
    Returns:
        np.ndarray: Boolean mask indicating bad ROIs.
    """
    # Get bad coverage indices for this subject and parcellation
    pc_indices = utils.get('PCidx', {})

    total_rois = parcellation + 19  # +19 for subcortical !!!!!
    bad_rois_mask = np.zeros(total_rois, dtype=bool)
    
    if subject_id in pc_indices and parcellation in pc_indices[subject_id]:
        valid_indices, bad_indices = get_valid_rois(utils, subject_id, parcellation)
                
        if len(bad_indices) > 0:
            bad_rois_mask[bad_indices] = True
        
        print(f"Subject {subject_id}, parcellation {parcellation}: {len(bad_indices)} bad ROIs")
        print(f"Bad ROI indices: {bad_indices}")
    else:
        print(f"Subject {subject_id}, parcellation {parcellation}: No bad ROIs found")
    
    print(f"Bad ROIs: {np.sum(bad_rois_mask)}/{total_rois}")
    
    return bad_rois_mask



def mask_triplets_with_bad_rois(oinfo_data : np.ndarray, bad_rois_mask: np.ndarray, parcellation: int):
    """
    Replace O-info values for triplets containing bad ROIs with NaN
    Inputs:
        oinfo_data (np.ndarray): Array of O-info values for all triplets.
        bad_rois_mask (np.ndarray): Boolean mask indicating bad ROIs.
        parcellation (int): Number of parcels in the parcellation.
    Returns:
        np.ndarray: Masked O-info array with NaNs for triplets containing bad ROIs.
    """
    total_rois = parcellation # + 19 - Subcortical removed as oinfo computed only on cortical
    all_triplets = list(combinations(range(total_rois), 3))
    
    print(f"Total triplets: {len(all_triplets)}")
    print(f"Original O-info shape: {oinfo_data.shape}")
    
    # Create a copy to avoid modifying original data
    masked_oinfo = oinfo_data.copy()
    n_masked = 0
    
    # Check each triplet and mask if it contains bad ROIs
    for i, triplet in enumerate(all_triplets):
        if any(bad_rois_mask[roi] for roi in triplet):
            masked_oinfo[i] = np.nan
            n_masked += 1
    
    print(f"Masked {n_masked}/{len(all_triplets)} triplets ({n_masked/len(all_triplets)*100:.1f}%)")
    
    return masked_oinfo




def get_zero_variance_mask(timeseries : np.ndarray, 
                           variance_threshold : float =1e-12):
    """
    Get a mask indicating which ROIs have zero or near-zero variance
    Inputs:
        timeseries (np.ndarray): Time series data of shape (timepoints, regions).
        variance_threshold (float): Threshold below which variance is considered zero.
    Returns:
        np.ndarray: Boolean mask indicating which regions have zero or near-zero variance.
    """
    region_stds = np.std(timeseries, axis=0)     # Compute variance for each region
    zero_var_mask = region_stds < variance_threshold    # Find regions with zero or very low variance

    return zero_var_mask




def load_and_mask_oinfo(oinfo_file_path : str, 
                        timeseries_data : dict, 
                        utils : dict, 
                        subject_id : str, 
                        parcellation : int, 
                        session : str = None, 
                        group : str = None,
                        DEBUG=False):
    """
    Load pre-computed O-info and mask triplets with bad ROIs and zero-variance regions using NaN.
    Inputs:
         oinfo_file_path (str): Path to the HDF5 file containing O-info data.
         utils (dict): Dictionary contained in the file rsfMRI_utils.pkl.
         subject_id (str): Identifier for the subject. Format: 'XXXGNV'.
         parcellation (int): Number of parcels in the parcellation.
    Returns:
         dict: Masked O-info data with NaNs for triplets containing bad ROIs.
         np.ndarray: Boolean mask indicating bad ROIs.
    """
    # Load O-info
    oinfo_data = {}
    with h5py.File(oinfo_file_path, "r") as f:
        for key in f.keys():
            oinfo_data[key] = f[key][:].flatten()  # Flatten to 1D
    
    if(DEBUG):
        print('Actual n of triplets: ')
        print(oinfo_data[key].shape)

    # Get bad ROIs mask from poor coverage regopns
    bad_rois_mask = get_bad_rois_mask(utils, 
                                      subject_id, 
                                      parcellation)
    
    # Determine which session/group key to use
    if session is not None:
        session_key = f"{session}_{parcellation}"
    elif group is not None:
        # For groups, use the first session in the group
        # e.g., 'G1_V01-V03' -> use 'V01'
        first_session = group.split('_')[1].split('-')[0]  # 'V01'
        session_key = f"{first_session}_{parcellation}"
    else:
        raise ValueError("Either session or group must be provided")
    
    # handle case where session_key might not exist
    if session_key not in timeseries_data:
        return None, None, None, None        
    timeseries = timeseries_data[session_key]

    # Get zero-variance regions from timeseries data and mask them
    zero_var_mask = get_zero_variance_mask(timeseries) ## todo check

    # Combine both masks
    combined_bad_mask = bad_rois_mask | zero_var_mask
    print(f"Bad poor coverage ROIs: {np.sum(bad_rois_mask)}")
    print(f"Zero variance ROIs: {np.sum(zero_var_mask)}")
    
    # Mask triplets containing any bad ROIs
    masked_oinfo = {}
    for subject_key, oinfo_values in oinfo_data.items():
        masked_oinfo[subject_key] = mask_triplets_with_bad_rois(
            oinfo_values, combined_bad_mask, parcellation
        )
    return masked_oinfo, combined_bad_mask, bad_rois_mask, zero_var_mask





def process_and_save_masked_oinfo(sessions_to_process : list =['V01', 'V15'], 
                                  parcellation:int=200, 
                                  groups_to_process:list=None, #Only if interested in processing groups of sessions
                                  main_folder='Katia_semester/Katia_Neurotin'):
    """
    Load, mask (with NaN for both bad pool coverage AND zero variance), and save O-info for all subjects
    Inputs:
         sessions_to_process (list): List of session identifiers to process.
         parcellation (int): Number of parcels in the parcellation.
    """
    utils = pickle.load(open(f'/media/RCPNAS/Data/{main_folder}/Cleaned/rsfMRI_utils.pkl', 'rb'))
    
    # Load timeseries data
    data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned'
    timeseries_data = {}
    pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))
    
    print("Loading timeseries data...")
    for pf in pickle_files:
        subjID = os.path.basename(pf).split('GNV_TC_Schaefer.pkl')[0]
        with open(pf, 'rb') as f:
            timeseries_data[subjID] = pickle.load(f)
        print(f"  Loaded {subjID}")
    
    # Base paths
    base_path = f"/media/RCPNAS/Data/{main_folder}/Results/WP2/Oinfo/Schaefer_200" ##TODO change appropriately
    output_base = f"/media/RCPNAS/Data/{main_folder}/Results/WP2/Oinfo_Masked/Schaefer_200" ##TODO change appropriately
    
    # Get all subject directories
    subject_dirs = [d for d in os.listdir(base_path) if d.endswith('GNV')]
    subject_dirs.sort()
    
    print(f"\nFound {len(subject_dirs)} subjects: {subject_dirs}")
    print(f"Processing sessions: {sessions_to_process}")
    
    for subject_dir in subject_dirs:
        subject_id = subject_dir  # e.g., '008GNV'
        subject_id_short = subject_id.replace('GNV', '')  # e.g., '008'
        print(f"\n=== Processing Subject: {subject_id} ===")

        #Groups of sessions
        if groups_to_process is not None:  
            for group in groups_to_process:
                print(f"  Processing group: {group}")
                oinfo_file = os.path.join(base_path, subject_dir, group, "Oinfo_group_0.hdf5")
                masked_oinfo, combined_bad_mask, bad_rois_mask, zero_var_mask = load_and_mask_oinfo(
                    oinfo_file, timeseries_data[subject_id_short], utils, subject_id, parcellation, session=None, group=group
                )
                # Create output directory
                output_dir = os.path.join(output_base, subject_dir, group)
                os.makedirs(output_dir, exist_ok=True)

                # Save masked O-info
                output_file = os.path.join(output_dir, "Oinfo_group_masked.hdf5")
                with h5py.File(output_file, 'w') as f:
                    if masked_oinfo is not None:
                        for key, data in masked_oinfo.items():
                            f.create_dataset(key, data=data)

                if masked_oinfo is None:
                    print(f"     No masked O-info saved for group {group} due to missing timeseries data.")
                    continue
                total_triplets = len(list(combinations(range(parcellation), 3)))
                n_valid_triplets = np.sum(~np.isnan(list(masked_oinfo.values())[0]))
                n_masked_triplets = total_triplets - n_valid_triplets
                print(f"     Saved enhanced masked O-info: {output_file}")
                print(f"     Triplets: {total_triplets} total, {n_valid_triplets} valid, {n_masked_triplets} masked")
                print(f"     Bad ROIs: {np.sum(bad_rois_mask)} poor coverage + {np.sum(zero_var_mask)} zero variance = {np.sum(combined_bad_mask)} total")

        #Single session
        if groups_to_process is None:
            for session in sessions_to_process:
                print(f"  Processing session: {session}")
                if subject_id_short  == '003':
                    oinfo_file = os.path.join(base_path, subject_dir, session, "Oinfo_single_aug0.hdf5")
                else:
                    oinfo_file = os.path.join(base_path, subject_dir, session, "Oinfo_single_aug.hdf5")
                if not os.path.exists(oinfo_file):
                    print(f" O-info file not found: {oinfo_file}, skipping...")
                    continue
                masked_oinfo, combined_bad_mask, bad_rois_mask, zero_var_mask = load_and_mask_oinfo(
                    oinfo_file, timeseries_data[subject_id_short], utils, subject_id, parcellation, session
                )
                
                # Create output directory
                output_dir = os.path.join(output_base, subject_dir, session)
                os.makedirs(output_dir, exist_ok=True)
                
                # Save masked O-info
                output_file = os.path.join(output_dir, "Oinfo_single_aug0_masked.hdf5")
                with h5py.File(output_file, 'w') as f:
                    for key, data in masked_oinfo.items():
                        f.create_dataset(key, data=data)
                
                total_triplets = len(list(combinations(range(parcellation + 19), 3)))
                n_valid_triplets = np.sum(~np.isnan(list(masked_oinfo.values())[0]))
                n_masked_triplets = total_triplets - n_valid_triplets
                
                print(f" Saved enhanced masked O-info: {output_file}")
                print(f" Triplets: {total_triplets} total, {n_valid_triplets} valid, {n_masked_triplets} masked")
                print(f" Bad ROIs: {np.sum(bad_rois_mask)} pool coverage + {np.sum(zero_var_mask)} zero variance = {np.sum(combined_bad_mask)} total")

    print(f"\nResults saved in: {output_base}")    
    return None



#################################################################################################################
# PROCESSING INVOLVED IN PAIRWISE O-INFO CORRELATION ACROSS SUBJECTS
#################################################################################################################

def upper_tri_flat(mat : np.ndarray):
    """
    Extract upper triangular part of matrix (without diagonal).
    Inputs:
        mat (np.ndarray): Square matrix.
    Returns:
        np.ndarray: 1D array of upper triangular values.
    """
    iu = np.triu_indices_from(mat, k=1)
    return mat[iu]


def load_all_oinfo_data(base_path = f"/media/RCPNAS/Data/Katia_semester/Katia_Neurotin/Results/WP2/Oinfo_Masked/Schaefer_200",
                        sessions : list=['V01', 'V15'], 
                        parcellation : int=200, 
                        ):
    """
    Load all O-info data for intersubject variability analysis
    Inputs:
        sessions (list): List of session identifiers to process.
        parcellation (int): Number of parcels in the parcellation.
    Returns:
        dict: Nested dictionary with O-info data for all subjects and sessions.
    """
    
    # Get all subject directories
    subject_dirs = [d for d in os.listdir(base_path) if d.endswith('GNV')]
    subject_dirs.sort()
    
    # Load timeseries data for projection
    data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned' ### TO BE CHANGED
    timeseries_data = {}
    pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))
    
    for pf in pickle_files:
        subjID = os.path.basename(pf).split('GNV_TC_Schaefer.pkl')[0]
        with open(pf, 'rb') as f:
            timeseries_data[subjID] = pickle.load(f)
    
    all_oinfo_data = {}
    
    for session in sessions:
        all_oinfo_data[session] = {
            'Oinfo_all': {},
            'Redundancy': {},
            'Synergy': {}
        }
        
        print(f"\nLoading data for session {session}...")
        
        for subject_dir in subject_dirs:
            subject_id = subject_dir.replace('GNV', '')  # e.g., '008'
            subject_key = subject_dir  # e.g., '008GNV'
            
            oinfo_file = os.path.join(base_path, subject_dir, session, "Oinfo_single_aug0_masked.hdf5")
            print(f"Processing {subject_id} from file: {oinfo_file}")
            if not os.path.exists(oinfo_file):
                print(f"Missing: {subject_id}/{session}")
                continue

            # Load O-info data
            with h5py.File(oinfo_file, "r") as f:
                oinfo_triplets = f[subject_key][:].flatten()
            
            # Get timeseries for projection
            session_key = f"{session}_{parcellation}"
            if subject_id in timeseries_data and session_key in timeseries_data[subject_id]:
                timeseries = timeseries_data[subject_id][session_key]
                n_nodes = timeseries.shape[1]
                n_nodes = parcellation
                oinfo_matrix, oinfo_pos, oinfo_neg = project_triplets_to_edges_sign(oinfo_triplets, n_nodes)

            all_oinfo_data[session]['Oinfo_all'][subject_id] = oinfo_matrix
            all_oinfo_data[session]['Redundancy'][subject_id] = oinfo_pos
            all_oinfo_data[session]['Synergy'][subject_id] = oinfo_neg

    return all_oinfo_data




def load_all_oinfo_data_groups(sessions:list, 
                               parcellation:int=200, 
                               main_folder='Katia_semester/Katia_Neurotin'):
    """
    Load all O-info data for intersubject variability analysis.
    Inputs:
        sessions (list): List of session identifiers to process.
        parcellation (int): Number of parcels in the parcellation.
    Returns:
        dict: Nested dictionary with O-info data for all subjects and sessions.
    """
    base_path = f"/media/RCPNAS/Data/{main_folder}/Results/WP2/Oinfo_Cortical/Schaefer_200"
    
    # Get all subject directories
    subject_dirs = [d for d in os.listdir(base_path) if d.endswith('GNV')]
    subject_dirs.sort()
    
    # Load timeseries data for projection
    data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned'
    pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))
    
    all_oinfo_data = {}
    
    for session in sessions:
        print(f"\nLoading data for session {session}...")

        all_oinfo_data[session] = {
            'Oinfo_all': {},
            'Redundancy': {},
            'Synergy': {}
        }

        for subject_dir in subject_dirs:
            subject_id  = subject_dir.replace('GNV', '')   # e.g. '008'
            subject_key = subject_dir                      # e.g. '008GNV'

            oinfo_file = os.path.join(
                base_path, subject_dir, session, "Oinfo_cortical_only.hdf5"
            )

            if not os.path.exists(oinfo_file):
                print(f"   Missing file: {oinfo_file}")
                continue

            with h5py.File(oinfo_file, "r") as f:
                if subject_key not in f:
                    print(f"   Missing dataset: {subject_key} in file {oinfo_file}")
                    continue
                oinfo_triplets = f[subject_key][:].flatten()

            oinfo_all, oinfo_pos, oinfo_neg = project_triplets_to_edges_sign(
                oinfo_triplets, parcellation
            )

            all_oinfo_data[session]['Oinfo_all'][subject_id] = oinfo_all
            all_oinfo_data[session]['Redundancy'][subject_id] = oinfo_pos
            all_oinfo_data[session]['Synergy'][subject_id] = oinfo_neg

    return all_oinfo_data


def build_pair_database_from_projected(
        oinfo_projected,
        yeoROIs,
        yeo_net,
        netA,
        netB,
        metrics=("Syn", "Red")
    ):
    """
    Builds a long-format DataFrame containing:
    Subject, Session, Metric, Network_Pair, Value

    Value is the average projected Oinfo for all ROI pairs
    (i in netA, j in netB).
    """

    # Get ROI indices for the two networks
    rois_A = [i for i, v in enumerate(yeoROIs) if v == yeo_net[netA]]
    rois_B = [i for i, v in enumerate(yeoROIs) if v == yeo_net[netB]]
    print(f"Network {netA} ROIs: {len(rois_A)} {rois_A}")
    print(f"Network {netB} ROIs: {len(rois_B)} {rois_B}")

    records = []

    for subject in oinfo_projected:
        for session in oinfo_projected[subject]:
            for metric in metrics:

                # 200×200 projected matrix
                mat = oinfo_projected[subject][session][metric]
                # Sanity check: see the indices of the block
                
                #print(f"Subject {subject}, Session {session}, Metric {metric}:")


                # Select ROI pairs (A,B)
                block = mat[np.ix_(rois_A, rois_B)]

                avg_val = np.nanmean(block)
                med_val = np.nanmedian(block)

                records.append({
                    "Subject": subject,
                    "Session": session,
                    "Metric": metric,
                    "Network_A": netA,
                    "Network_B": netB,
                    "Network_Pair": f"{netA}-{netB}",
                    "Value": avg_val,
                    "Median_Value": med_val
                })
    print(f"Network pair {netA}-{netB} ROIs: {len(records)}")
    print(f"ROI pairs in block: {len(rois_A)} × {len(rois_B)} = {len(rois_A)*len(rois_B)}")


    return pd.DataFrame(records)


def build_single_pair_oinfo_db(subjects, sessions, base_dir, yeoROIs,
                               target_pair=(4, 6)):
    """
    Returns a dataframe with:
    Subject | Session | Metric | Net1 | Net2 | Value
    Only rows for the selected pair (min, max) order.
    """

    pair_a, pair_b = sorted(target_pair)
    rows = []

    n_regions = len(yeoROIs)
    triplets = list(itertools.combinations(range(n_regions), 3))

    print(f"Extracting only pair {pair_a}-{pair_b}")

    for session in tqdm(sessions, desc="Sessions"):
        for subj in subjects:

            # Load Oinfo dump (1 value per triplet)
            oinfo = load_subject_oinfo(subj, session, base_dir)
            if oinfo is None:
                print(f"Skipping {subj}-{session} (missing Oinfo)")
                continue
            oinfo = np.array(oinfo)

            # Loop over triplets
            for idx, (i, j, k) in enumerate(triplets):

                value = oinfo[idx]
                if value == 0:
                    continue

                # Determine metric
                metric = "Red" if value > 0 else "Syn"

                # Triplet → 3 unordered pairs
                pairs = [
                    tuple(sorted((yeoROIs[i], yeoROIs[j]))),
                    tuple(sorted((yeoROIs[i], yeoROIs[k]))),
                    tuple(sorted((yeoROIs[j], yeoROIs[k]))),
                ]

                # Keep only matching pair
                if (pair_a, pair_b) in pairs:
                    rows.append({
                        "Subject": subj,
                        "Session": session,
                        "Metric": metric,
                        "Net1": pair_a,
                        "Net2": pair_b,
                        "Value": value
                    })

    df = pd.DataFrame(rows)
    print(f"Done. Final dataframe has {len(df)} rows.")
    return df


def build_network_database(
    oinfo_data,
    yeoROIs,
    yeo_net,
    networks,
    metrics=("Syn", "Red")
):
    """
    Builds a long-format DataFrame for 2+ networks.
    
    Parameters:
        oinfo_data (dict): oinfo or projected oinfo data.
        yeoROIs (list): ROI to network mapping.
        yeo_net (dict): Network name to ROI label mapping.
        networks (list of str): Networks to include (2 or more).
        metrics (tuple): Metrics to include.
    Returns:
        (df): Columns: Subject, Session, Metric, Network_*, Network_Pair, Value, Median_Value
    """
    roi_indices = []
    for net in networks:
        rois = [i for i, v in enumerate(yeoROIs) if v == yeo_net[net]]
        roi_indices.append(rois)
        print(f"Network {net} ROIs: {len(rois)} {rois}")
    
    records = []
    
    for subject in oinfo_data:
        for session in oinfo_data[subject]:
            for metric in metrics:
                mat = oinfo_data[subject][session][metric]
                
                # all roi combinations
                block = mat[np.ix_(*roi_indices)]
                
                avg_val = np.nanmean(block)
                med_val = np.nanmedian(block)
                
                rec = {
                    "Subject": subject,
                    "Session": session,
                    "Metric": metric,
                    "Networks": "-".join(networks),
                    "Value": avg_val,
                    "Median_Value": med_val
                }
                
                # Add seperate columns for each net
                for idx, net in enumerate(networks):
                    rec[f"Network_{chr(65+idx)}"] = net 
                
                records.append(rec)
    
    total_combinations = np.prod([len(r) for r in roi_indices])
    print(f"Network combination {networks} records: {len(records)}")
    print(f"ROI combinations in block: {total_combinations}")
    
    return pd.DataFrame(records)


