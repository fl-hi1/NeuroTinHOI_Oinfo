import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import copy
import jax

# Set device (Should print CPU)
print(jax.devices())  

# Standard library imports
import sys
import os
import glob
import time
import sys
import argparse
from itertools import combinations

# Scientific and I/O libraries
import numpy as np
from scipy.stats import zscore
import pickle
import h5py

# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Aggiungi la sottocartella utils dentro la parent
main_folder='Katia_semester/Katia_Neurotin'

utils_dir = f'/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = f'/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0, utils_Oinfo)

# Main package for computing O-inf
# https://github.com/brainets/hoi

import hoi  
#Parallel computing
from joblib import Parallel, delayed
from utils_Oinfo.utils_Oinfo_computation import augment_data
from Oinfo_FC_reorganization_in_progress.utils_FC_comparison import compute_functional_connectivity

##################### MAIN CODE TO COMPUTE FC ############################

data_out = f'/media/RCPNAS/Data/NeuroTin_HOI/Cleaned/NF' #'../../Cleaned' 
data_all = {}
pickle_files = glob.glob(os.path.join(data_out, '*/*_TC_Schaefer.pkl'))

# load data 
for pf in pickle_files:
    subjID, session = os.path.basename(pf).split('GNV_') #subjID ex 002
    sessionID = session.split('_TC_Schaefer.pkl')[0]

    with open(pf, 'rb') as f:
        if subjID not in data_all:
            data_all[subjID] = {}
        data_all[subjID][sessionID] = pickle.load(f)

# load utils for each subject
utils_all = {}
pickle_utils_files = glob.glob(os.path.join(data_out, '*/*_utils.pkl'))
for pf in pickle_utils_files:
    with open(pf, 'rb') as f:
        subjID = os.path.basename(pf).split('GNV_')[0] #subjID ex 002
        utils_all[subjID]=pickle.load(f)

Nparcels=200 # plus 19 subcortical
PARCELLATION_KEY = f'r{Nparcels}'
OUTPUT_FOLDER = output_folder=f'/media/RCPNAS/Data/{main_folder}/Results/WP2/FC'

################################################################################
# REMOVE TIMEPOINTS WITH BAD Framewise Displacement
################################################################################

data_all_cleaned=copy.deepcopy(data_all)

for subj_id in data_all.keys():
    utils_subject = utils_all[subj_id]
    total_nb_run = utils_subject['total_nb_runs_NF']
    idx_run = 0
    print(f'Subject for bad timepoints :{subj_id} with total nb run {total_nb_run}')
    for session_id in data_all[subj_id].keys():
        for run_key in data_all[subj_id][session_id].keys(): 
            # ordered run list
            all_runs = []
            for session_id in sorted(data_all[subj_id].keys()):
                for run_key in sorted(data_all[subj_id][session_id].keys()):
                    if run_key.endswith('_'+str(Nparcels)):
                        all_runs.append((session_id, run_key))

            for idx_run, (session_id, run_key) in enumerate(all_runs):

                bad_timepoints = utils_subject['skipped_FDs_frames_NF'][:, idx_run]

                bad_timepoints = [t-1 for t in bad_timepoints if t >= 1] # matlab to python indexing

                data_clean = data_all[subj_id][session_id][run_key]

                # FD mask
                if len(bad_timepoints) > 0:
                    mask_bad = np.ones(data_clean.shape[0], dtype=bool)
                    mask_bad[np.array(bad_timepoints).astype(int)] = False
                    data_clean = data_clean[mask_bad, :]

                data_all_cleaned[subj_id][session_id][run_key] = data_clean


################################################################################
# COMPUTE AGGREGATED FC FOR A SESSION
################################################################################

COMBINATIONS = np.array(list(combinations(range(Nparcels), 2)), dtype=np.int16)
VARIANCE_THRESHOLD =1e-12

def process_session(session_key, data_dict, Pcx, m, mask):

    print(f'\nSession: {session_key}')

    ts_list = []

    for run_key in data_dict[session_key].keys():

        if not run_key.endswith('_'+str(Nparcels)):
            continue

        ts = data_dict[session_key][run_key]
        print(f"Run {run_key} shape before z-scoring: {ts.shape}")

        ts = zscore(ts, axis=0, nan_policy='omit')
        ts_list.append(ts)

    if len(ts_list) == 0:
        print(f"{session_key}: missing runs → skipped")
        return session_key, None
    
    # concatenate runs 
    ts_concat = np.concatenate(ts_list, axis=0)
    print(f"{session_key}: concatenated shape {ts_concat.shape}") 

    # compute FC only for 200 first regions and not 19 subcortical
    FC = compute_functional_connectivity(ts_concat[:,:Nparcels]) # (200x200) matrix
    print(f'FC shape (should be 200x200):{FC.shape}')
    if mask:
        # mask poor region coverage and low variance region
        region_stds = np.std(ts_concat[:,:Nparcels], axis=0)    # Compute variance for each region
        zero_var_region = region_stds < VARIANCE_THRESHOLD    # Find regions with zero or very low variance
        Pcx = list(filter(lambda idx: idx <200, Pcx))
        # Pcx_mask = np.zeros_like(FC)
        # Pcx_mask[Pcx,:] = True
        # Pcx_mask[:,Pcx] = True
        #Pcx_mask = np.isin(COMBINATIONS, Pcx).any(axis=1)
        bad_regions = np.where(zero_var_region)[0]
        regions = np.unique(np.concatenate((np.array(Pcx), bad_regions)))
        print(f'regions:{regions}')
        # zero_var_mask = np.zeros_like(FC)
        # zero_var_mask[bad_regions,:] = True
        # zero_var_mask[:,bad_regions] = True

        mask_array = np.zeros_like(FC, dtype=bool)
        mask_array[regions,:] = True
        mask_array[:,regions] = True
        print(f'mask shape :{mask_array.shape}')
        FC[mask_array] = np.nan

    return f'S{session_key[1:]}', FC

################################################################################
# COMPUTE AGGREGATED FC FOR A SUBJECT WITH SESSION PROCESSED IN PARALLEL
################################################################################

def compute_FC_aggregated_subject(data_dict, subj_key, mask=True, m=3, save=False, output_folder=OUTPUT_FOLDER):

    print("\n=== Computing O-info for aggregated runs ===")

    utils_subject = utils_all[subj_key]
    Pcx = utils_subject['inds_to_NaN_NF'][PARCELLATION_KEY]-1
    Pcx = [int(idx)for idx in Pcx]

    print(f"\nSubject: {subj_key}")
    FC_session = {}
    # Parallel sessions computation
    results = Parallel(n_jobs=-1)(delayed(process_session)(session_key, data_dict, Pcx, m, mask)for session_key in data_dict.keys())

    subj_results = dict(results)

    print("\n=== FC FINISHED COMPUTING ===")

    return subj_results

################################################################################
# COMPUTE SPECIFIC SUBJECTS AND ALL SESSION
################################################################################

SUBJECT_IDS = ['002', '003', '004', '005', '008', '012', '013', '016', '020', '021', '023', '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
PARCELLATION=Nparcels

AUGMENTATION = 0  # Duplicate every X timepoints - KEEP AT ZERO FOR NO AUGMENTATION!!!!! DEFAULT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subjectIDs",
        nargs="+",
        type=str,
        default=SUBJECT_IDS,
        help="List of subjects (example: 003 004 005)"
    )

    args = parser.parse_args()

    SUBJECT_IDS = args.subjectIDs

    print(f"Computing Oinfo for subjects IDs: {SUBJECT_IDS}")

    FC_total = {}
    for subject_id in SUBJECT_IDS:
        subject_key = f"{subject_id}"

        if subject_key in data_all_cleaned:
            data_single = data_all_cleaned[subject_key]
            #data_single = augment_data(data_single, AUGMENTATION)

            print(f"\nProcessing subject: {subject_key}")

            start_time = time.time()

            FC_subject = compute_FC_aggregated_subject(
                data_single,
                subject_key,
                mask=True,
                m=3,
                save=True,
                output_folder=OUTPUT_FOLDER
            )
            FC_total[f'{subject_key}GNV'] = FC_subject
            end_time = time.time()

            print(f"Time taken for {subject_key}: {end_time - start_time:.2f} seconds")
        else:
            print(f"Subject {subject_key} not found in data")

    OUTPUT_PATH = os.path.join(OUTPUT_FOLDER, 'FC_update.pkl')
    # Save to disk
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(FC_total, f)
    print(f"  FC saved to: {OUTPUT_PATH}")   