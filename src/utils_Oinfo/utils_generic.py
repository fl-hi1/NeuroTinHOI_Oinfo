import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import jax
import jax.numpy as jnp
print(jax.devices())  # ora dovrebbe mostrare solo CPU

# Standard library imports
import sys
import os
import pandas as pd
import copy 
# Scientific and I/O libraries
import numpy as np
from scipy.io import loadmat
import pickle
import h5py
from matplotlib import rcParams
rcParams["font.family"] = ["DejaVu Serif"]

import matplotlib.pyplot as plt
from collections import defaultdict,OrderedDict
from matplotlib import patches
import nibabel as nib


# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Aggiungi la sottocartella utils dentro la parent
utils_dir = '/media/RCPNAS/Data/NeuroTin_HOI/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo='/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0,utils_Oinfo)

import utils_Oinfo.utils_FC_comparison as utils

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)



def load_all_datasets(file_path : str):
    """ 
    Load all datasets from an HDF5 file into a dictionary.
    Inputs:
        file_path (str): Path to the HDF5 file.
    Returns:
        dict: A dictionary containing all datasets.
    """
    data_dict = {}
    with h5py.File(file_path, "r") as f:
        print(f"\nFile: {file_path}")
        for key in f.keys():
            print(f" - Dataset: {key}, shape: {f[key].shape}")
            data_dict[key] = f[key][:]
    return data_dict



def remove_timepoints_high_FD(data_all, Nregions, rsfMRI_utils, REMOVE_SUBCORTICAL, Nsubcortical=19,DEBUG=False):

    data_all_cleaned=copy.deepcopy(data_all)
    for subj_file, sessions in data_all.items():
        
        # estrai l'ID soggetto dal nome file, es: '008GNV_TC_Schaefer.pkl' -> '008GNV'
        subj_id = subj_file.split('_')[0]
        # subj_id = subj_id + 'GNV'  
        
        for session_key, data in sessions.items():

            # applica solo se Nparcels = 200
            if not session_key.endswith('_'+str(Nregions)):
                continue

            # estrai l'ID sessione dal nome, es: 'V03_200' -> 'V03'
            session_id = session_key.split('_')[0]
            
            # prendi i timepoints da rimuovere
            bad_timepoints = rsfMRI_utils['FDindices'].get(subj_id, {}).get(session_id, np.array([], dtype=int))

            # converti sempre in interi
            bad_timepoints = bad_timepoints.astype(int)

            data_clean = data  # default to original data if no bad timepoints

            if bad_timepoints.size > 0:
                
                # mantieni tutti i timepoints tranne quelli in bad_timepoints
                mask = np.ones(data.shape[0], dtype=bool)
                mask[bad_timepoints] = False
                data_clean = data[mask, :]
                
            # aggiorna il dataset
            data_all_cleaned[subj_file][session_key] = data_clean
            print(f"Subject {subj_file} Session: {session_key}: After Removing bad FD timepoints:", data_clean.shape)
    
    return data_all_cleaned



def concatenate_sessions_200(data_all_cleaned, subj, session_groups):
    concatenated_data = {}
    for group_name, sessions in session_groups.items():
        data_list = []
        for session in sessions:
            session_key = f"{session}_200"
            if session_key in data_all_cleaned[subj]:
                data_list.append(data_all_cleaned[subj][session_key])
        if data_list:
            concatenated_data[group_name] = np.vstack(data_list)
    return concatenated_data



def load_all_subjects_oinfo(base_dir, subjects, sessions, parcellation=200):
    all_oinfo = {}
    for subj in subjects:
        all_oinfo[subj] = {}
        for session in sessions:
            loaded = utils.load_subject_oinfo(subj, session, base_dir)
            if loaded is not None:
                all_oinfo[subj][session] = loaded
            else:
                print(f"Oinfo data missing for subject {subj}, session {session}.")
    return all_oinfo



def process_all_sessions(base_dir, sessions, subjects, parcellation=200):
    group_results = {}

    for session in sessions:
        print(f"\n=== Session {session} ===")

        o_total_list, o_pos_list, o_neg_list = [], [], []
        
        for subj in subjects:
            loaded = utils.load_subject_oinfo(subj, session, base_dir)
            if loaded is None:
                print(f"Skipping subject {subj} for session {session} due to missing Oinfo data.")
                continue
            oinfo_proj, pos_mat, neg_mat = utils.project_triplets_to_edges_sign(loaded, parcellation)
            o_pos_list.append(pos_mat)
            o_neg_list.append(neg_mat)

            print("Shape of oinfo_proj:", oinfo_proj.shape)
        
        # Stack and average (ignoring NaNs)
        o_pos_mean = np.nanmean(np.stack(o_pos_list, axis=0), axis=0)
        o_neg_mean = np.nanmean(np.stack(o_neg_list, axis=0), axis=0)
        
        group_results[session] = {
            'Red': o_pos_mean,
            'Syn': o_neg_mean}
    return group_results




def group_edges_by_network(M, yeoROIs, id_to_name):
    # 1️estrai gli edge dalla upper-triangular matrix
    rows, cols = np.triu_indices(M.shape[0], k=1)
    edges = list(zip(rows, cols))
    edges_int = [(int(u), int(v)) for u, v in edges]
    weights = M[rows, cols]

    # 2️raggruppa edges per network / cross-network
    edge_groups = defaultdict(list)
    for (node1, node2), w in zip(edges_int, weights):
        net1 = id_to_name[yeoROIs[node1]]
        net2 = id_to_name[yeoROIs[node2]]
        key = "-".join(sorted([net1, net2]))  # cross-network
        edge_groups[key].append((node1, node2))
    return edge_groups



def get_network_rois(yeoROIs, yeo_net):
    """
    Returns a dictionary: network_name → list of ROI indices
    """
    net_rois = {name: [] for name in yeo_net.keys()}

    for roi, net_id in enumerate(yeoROIs):
        for name, nid in yeo_net.items():
            if net_id == nid:
                net_rois[name].append(roi)

    return net_rois


def reorder_matrix(mat, order):
    matrix = np.asarray(mat)
    order = np.asarray(order)
    return matrix[order][:, order]


##### 
# UTILS FOR HANDLING THE ATLASES
####

# --------------------------------------------------------------------------
# LOAD LUT + ATLAS
# --------------------------------------------------------------------------
def load_yeo17(atlas_path, lut_path):
    """
    Load Yeo 17-network parcellation (Schaefer 200 parcels) from NIfTI + LUT.

    Returns
    -------
    atlas : np.ndarray
        3D atlas array with parcel indices.
    lut_df : pd.DataFrame
        LUT with columns ['index','R','G','B','label','network17'].
    parcel_to_network : dict
        Mapping: parcel index (1–N) → canonical Yeo17 network string.
    """
    # Load atlas
    atlas_img = nib.load(atlas_path)
    atlas = atlas_img.get_fdata().astype(int)

    # Load LUT
    lut_df = pd.read_csv(
        lut_path,
        sep=r"\s+",
        header=None,
        names=["index", "R", "G", "B", "label"]
    )

    # Parse canonical network names
    lut_df = parse_yeo17_networks(lut_df)

    # parcel → network mapping
    parcel_to_network = dict(zip(lut_df["index"], lut_df["network17"]))

    return atlas, lut_df, parcel_to_network


# --------------------------------------------------------------------------
# pARSE CANONICAL YEO17 NETWORK NAMES
# --------------------------------------------------------------------------
def parse_yeo17_networks(lut_df):
    """
    Extract canonical Yeo-17 network names from Schaefer LUT.
    Example:
        '17Networks_LH_VisCent_ExStr_3' → 'VisCent'
    """
    # Extract only the canonical first component (VisCent, SomMotA...)
    lut_df["network17"] = lut_df["label"].str.extract(
        r"17Networks_(?:LH|RH)_([A-Za-z0-9]+?)(?:_[A-Za-z0-9]+)?_"
    )

    # Warn if any labels failed to parse
    if lut_df["network17"].isna().any():
        bad = lut_df[lut_df["network17"].isna()]["label"].tolist()
        print("⚠ Warning: could not parse Yeo17 network from labels:")
        for b in bad:
            print("   •", b)

    return lut_df


# --------------------------------------------------------------------------
# MAP TO NETWORK INDICES (Yeo17 order)
# --------------------------------------------------------------------------
def yeo17_mappings(lut_df, Nregions):
    """
    Produce:
        Nregions   - number of parcels
        yeoOrder   - ordering vector sorted by network index
        yeoROIs    - vector of size Nregions with network-index per parcel
        yeo_net    - dict mapping canonical name → index
    """

    # Canonical Yeo-17 network ordering (Schaefer 17-net)
    yeo_networks = [
        'VisCent', 'VisPeri',
        'SomMotA', 'SomMotB',
        'DorsAttnA', 'DorsAttnB',
        'SalVentAttnA', 'SalVentAttnB',
        'LimbicA', 'LimbicB',
        'ContA', 'ContB', 'ContC',      # <-- FIXED
        'DefaultA', 'DefaultB', 'DefaultC', 
        'TempPar'
    ]
    yeo_net = {name: i for i, name in enumerate(yeo_networks)}

    # Ensure we have network17 column
    if "network17" not in lut_df.columns:
        lut_df = parse_yeo17_networks(lut_df)

    # Select first Nregions parcels
    networks = lut_df["network17"].values[:Nregions]

    # Map network names → integer indices
    yeoROIs = np.array([yeo_net[n] for n in networks])

    # Sorting order by network index
    yeoOrder = np.argsort(yeoROIs)

    return Nregions, yeoOrder, yeoROIs, yeo_net


