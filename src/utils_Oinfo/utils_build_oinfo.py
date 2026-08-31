import os
import sys
import glob
import pickle
import numpy as np
import argparse
from itertools import combinations, permutations
import pandas as pd

# Add paths
sys.path.append('..')

main_dir='NeuroTin_HOI'
utils_dir = f'/media/RCPNAS/Data/{main_dir}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)
utils_Oinfo = f'/media/RCPNAS/Data/{main_dir}/Code/HOI/utils/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0, utils_Oinfo)
import utils_Oinfo.utils_FC_comparison as utils #for the projection...


def create_oinfo_matrix_unprojected(oinfo, parcellation, fill_nan='NaN'):
    """
    Create a full symmetric 3D O-information tensor.

    Each triplet value is written to all permutations of (i, j, k),
    so the tensor is symmetric across axes.

    Returns
    -------
    matrix : full O-information tensor
    pos_matrix : tensor containing only positive values
    neg_matrix : tensor containing only negative values
    """

    matrix = np.full((parcellation, parcellation, parcellation), np.nan)
    pos_matrix = np.full((parcellation, parcellation, parcellation), np.nan)
    neg_matrix = np.full((parcellation, parcellation, parcellation), np.nan)

    triplets = list(combinations(range(parcellation), 3))

    if( fill_nan=='NaN'):
        Nan_val=np.nan

    if( fill_nan=='0'):
        Nan_val=0

    for idx, (i, j, k) in enumerate(triplets[:len(oinfo)]):
        oinfo_val = oinfo[idx]

        if np.isnan(oinfo_val):
            continue

        for perm in permutations((i, j, k)):
            matrix[perm] = oinfo_val

            if oinfo_val > 0:
                pos_matrix[perm] = oinfo_val
                neg_matrix[perm] = Nan_val
            elif oinfo_val < 0:
                neg_matrix[perm] = oinfo_val
                pos_matrix[perm] = Nan_val

    return matrix, pos_matrix, neg_matrix


def build_oinfo_database(base_dir, 
                         sessions,
                         projected,
                         parcellation, 
                         output_path,
                         SAVE=False,
                         GSR=False,
                         fill_nan='NaN'):
    """
    Build hierarchical O-information database.
    
    Parameters
    ----------
    base_dir : str
        Base directory containing O-info data (subject folders)
    sessions : list
        List of session identifiers (e.g., ['V01', 'V02', ...])
    projected : bool
        If True builds projected database (200x200) il False builds unprojected database (200x200x200)
    parcellation : int
        Number of parcels (e.g., 200)
    output_path : str
        Path to save the database pickle file
    
    Returns
    -------
    oinfo_database : dict
        Nested dict: oinfo_database[subject][session][metric] -> 200x200(x200) matrix
    """
    
    subjects = sorted([s for s in os.listdir(base_dir) if s.startswith('0')])
    oinfo_database = {}
    
    print(f"Building O-information database...")
    print(f"  Base dir: {base_dir}")
    print(f"  Subjects: {len(subjects)}")
    print(f"  Sessions: {len(sessions)}")
    print(f"  Parcellation: {parcellation}")
    print()
    
    GSR_SUFFIX=''
    if(GSR):
        GSR_SUFFIX='_GSR'
    print(F'GSR Suffix: {GSR_SUFFIX}')
    
    for subj in subjects:
        print(f"=== Subject {subj} ===")
        oinfo_database[subj] = {}
        
        for session in sessions:
            print(f'Session: {session}')
            # Load O-info triplets for this subject-session
            loaded = utils.load_subject_oinfo(subj, session, base_dir, filename=f'Oinfo_single_aug0{GSR_SUFFIX}_masked.hdf5')
            
            if loaded is None:
                print(f"  {session} Missing")
                continue
            
            if projected:
                # Project triplets to edges with sign separation
                o_total, o_pos, o_neg = utils.project_triplets_to_edges_sign(loaded, parcellation)
            else :
                # create triplets matrix with sign separation
                o_total, o_pos, o_neg = create_oinfo_matrix_unprojected(loaded, parcellation,fill_nan=fill_nan)
            
            # Store the three projected matrices
            oinfo_database[subj][session] = {
                'Red': o_pos,          
                'Syn': o_neg           
            }  
            print(f"  {session}: (shapes: {o_total.shape})")
        
        print()
    
    if(SAVE):
    # Save to disk
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(oinfo_database, f)
        print(f"  Database saved to: {output_path}")    
    return oinfo_database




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
                # print(f"Subject {subject}, Session {session}, Metric {metric}:")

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


def load_oinfo_database(database_path, DEBUG=False):
    """
    Load O-information database from disk.
    
    Parameters
    ----------
    database_path : str
        Path to the database pickle file
    
    Returns
    -------
    oinfo_database : dict
        Nested dict: oinfo_database[subject][session][metric] -> matrix
    """
    with open(database_path, 'rb') as f:
        oinfo_database = pickle.load(f)
    print(f"  Database loaded from: {database_path}")
    print(f"  Subjects: {len(oinfo_database)}")

    if(DEBUG):
        first_subject = list(oinfo_database.keys())[0]
        first_session = list(oinfo_database[first_subject].keys())[0]
        example_shape = oinfo_database[first_subject][first_session]['total'].shape
        print(f"  Example: oinfo_database['{first_subject}']['{first_session}']['total'].shape = {example_shape}")
    return oinfo_database


def get_matrix(oinfo_database, subject, session, metric='total'):
    """
    Convenience function to retrieve a specific matrix.
    
    Parameters
    ----------
    oinfo_database : dict
        The O-information database
    subject : str
        Subject ID (e.g., '001GNV')
    session : str
        Session ID (e.g., 'V01')
    metric : str
        One of ['total', 'pos', 'neg']
    
    Returns
    -------
    matrix : ndarray
        200x200 O-information matrix, or None if not found
    """
    
    try:
        return oinfo_database[subject][session][metric]
    except KeyError:
        print(f"Warning: No data for subject={subject}, session={session}, metric={metric}")
        return None

    