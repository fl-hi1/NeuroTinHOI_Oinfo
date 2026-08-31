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

#For GSR
from nilearn.signal import clean

# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Aggiungi la sottocartella utils dentro la parent
main_folder='NeuroTin_HOI'

utils_dir = f'/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = f'/media/RCPNAS/Data/{main_folder}/Code/HOI/utils/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0, utils_Oinfo)

# Main package for computing O-inf
# https://github.com/brainets/hoi

import hoi  

#Parallel computing
from joblib import Parallel, delayed
from utils_Oinfo.utils_Oinfo_computation import augment_data

##################### MAIN CODE TO COMPUTE O-INFO ############################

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
OUTPUT_FOLDER = output_folder=f'/media/RCPNAS/Data/{main_folder}/Results/WP2/06_Oinfo/WP2'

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
# COMPUTE AGGREGATED OINFO FOR A SESSION
################################################################################

COMBINATIONS = np.array(list(combinations(range(Nparcels), 3)), dtype=np.int16)
VARIANCE_THRESHOLD =1e-12

def process_session(session_key, 
                    data_dict,
                    Pcx, 
                    m, 
                    MASK, 
                    PERFORM_GSR=False, 
                    COMPUTE_TC_DTC_ONLY=False):

    print(f'\nSession: {session_key}')

    ts_list = []

    for run_key in data_dict[session_key].keys():

        if not run_key.endswith('_'+str(Nparcels)):
            continue

        ts = data_dict[session_key][run_key][:,:Nparcels] ##Added by me to remove subcortical promptly

        print(f"Run {run_key} shape before z-scoring: {ts.shape}")

        if(PERFORM_GSR):

            Pcx_gsr = Pcx[Pcx < Nparcels]
            Pcx_gsr = Pcx_gsr.astype(int)
            pcx_mask_regions = np.zeros(Nparcels, dtype=bool)
            pcx_mask_regions[Pcx_gsr] = True

            print(f"Performing GSR before z-scoring")
            global_signal =ts[:,~pcx_mask_regions].mean(axis=1, keepdims=True)
            ts = clean(
                ts,
                confounds=global_signal,
                detrend=True,
                standardize=False,
                )
            
        ts = zscore(ts, axis=0, nan_policy='omit')
        ts_list.append(ts)

    if len(ts_list) == 0:
        print(f"{session_key}: missing runs → skipped")
        return session_key, None
    
    # concatenate runs 
    ts_concat = np.concatenate(ts_list, axis=0)
    print(f"{session_key}: concatenated shape {ts_concat.shape}") 

    #Compute quantities only for the mask
    region_stds = np.std(ts_concat[:,:Nparcels], axis=0)    # Compute variance for each region
    zero_var_region = region_stds < VARIANCE_THRESHOLD    # Find regions with zero or very low variance
    Pcx_mask = np.isin(COMBINATIONS, Pcx).any(axis=1)
    bad_regions = np.where(zero_var_region)[0]
    zero_var_mask = np.isin(COMBINATIONS, np.where(bad_regions)[0]).any(axis=1)
    mask = Pcx_mask | zero_var_mask

    if(COMPUTE_TC_DTC_ONLY):
        model_TC = hoi.metrics.TC(ts_concat[:,:Nparcels])
        TC = model_TC.fit( minsize=3, maxsize=3)
        model_DTC = hoi.metrics.DTC(ts_concat[:,:Nparcels])
        DTC = model_DTC.fit(minsize=3, maxsize=3)
        if MASK:
            TC=TC.copy()
            DTC=DTC.copy()
            TC[mask] = np.nan
            DTC[mask] = np.nan
    else:
        # compute Oinfo 
        model_oinfo = hoi.metrics.Oinfo(ts_concat[:,:Nparcels]) # compute only for Nparcels first regions and not 19 subcortical
        Oinfo = model_oinfo.fit(minsize=m, maxsize=m) 
        if MASK:
            Oinfo = Oinfo.copy()
            # mask poor region coverage and low variance region
            Oinfo[mask] = np.nan
        return session_key, Oinfo

    return session_key, (TC, DTC)

################################################################################
# COMPUTE AGGREGATED OINFO FOR A SUBJECT WITH SESSION PROCESSED IN PARALLEL
################################################################################

def compute_Oinfo_aggregated_subject(data_dict, 
                                     subj_key, 
                                     MASK=True, 
                                     m=3, 
                                     PERFORM_GSR=False, 
                                     COMPUTE_TC_DTC_ONLY=False,
                                     save=False, 
                                     output_folder=OUTPUT_FOLDER):

    if(COMPUTE_TC_DTC_ONLY):
        print("\n=== Computing TC and DTC for aggregated runs ===")
    else:
        print("\n=== Computing O-info for aggregated runs ===")

    utils_subject = utils_all[subj_key]
    Pcx = utils_subject['inds_to_NaN_NF'][PARCELLATION_KEY]-1
    print(f"\nSubject: {subj_key}")

    # Parallel sessions computation
    results = Parallel(n_jobs=1)( ###
        delayed(process_session)(session_key, data_dict, Pcx, m, MASK, PERFORM_GSR, COMPUTE_TC_DTC_ONLY)
        for session_key in data_dict.keys()
    )

    subj_results = dict(results)
    GSR_SUFFIX=''
    MASK_SUFFIX=''
    if MASK:
        MASK_SUFFIX='_masked'
    if PERFORM_GSR: 
        GSR_SUFFIX='_GSR_onlynonpcidx'

    if(not COMPUTE_TC_DTC_ONLY):
        for session_key, Oinfo in subj_results.items():

            if save and Oinfo is not None:
                if MASK :
                    method_label='Oinfo_Masked'
                else :
                    method_label='Oinfo'
                parcel=f'Schaefer_{Nparcels}'
                session= f"S{session_key[1:]}"
                subject_label=f"{subj_key}GNV"

                # Save computated Oinfo in file
                subject_full_path = os.path.join(output_folder, method_label, parcel, subject_label, session)
                os.makedirs(subject_full_path, exist_ok=True)
                filename = f'Oinfo_single_aug{AUGMENTATION}{GSR_SUFFIX}{MASK_SUFFIX}.hdf5'
                filepath = os.path.join(subject_full_path, filename)
                with h5py.File(filepath, 'w') as hf:
                    hf.create_dataset(subject_label, data=np.array(Oinfo))

                print(f"Saved Oinfo to: {filepath}")
        print("\n=== OINFO FINISHED COMPUTING ===")
    else:
        for session_key,  (TC, DTC) in subj_results.items():
            if save and TC is not None:
                if MASK :
                    method_label='TC_Masked'
                else :
                    method_label='TC'
                parcel=f'Schaefer_{Nparcels}'
                session= f"S{session_key[1:]}"
                subject_label=f"{subj_key}GNV"
                # Save computated tc in file
                subject_full_path = os.path.join(output_folder, method_label, parcel, subject_label, session)
                os.makedirs(subject_full_path, exist_ok=True)
                filename = f'TC_single_aug{AUGMENTATION}{GSR_SUFFIX}{MASK_SUFFIX}.hdf5'
                filepath = os.path.join(subject_full_path, filename)
                with h5py.File(filepath, 'w') as hf:
                    hf.create_dataset(subject_label, data=np.array(TC))
                print(f"Saved TC to: {filepath}")

            if save and DTC is not None:
                if MASK :
                    method_label='DTC_Masked'
                else :
                    method_label='DTC'
                session= f"S{session_key[1:]}"
                subject_label=f"{subj_key}GNV"
                # Save computated tc in file
                subject_full_path = os.path.join(output_folder, method_label, parcel, subject_label, session)
                os.makedirs(subject_full_path, exist_ok=True)

                filename = f'DTC_single_aug{AUGMENTATION}{GSR_SUFFIX}{MASK_SUFFIX}.hdf5'
                filepath = os.path.join(subject_full_path, filename)
                with h5py.File(filepath, 'w') as hf:
                    hf.create_dataset(subject_label, data=np.array(DTC))
                print(f"Saved DTC to: {filepath}")

        print("\n=== TC and DTC FINISHED COMPUTING ===")

    return subj_results


################################################################################
# COMPUTE SPECIFIC SUBJECTS AND ALL SESSION
################################################################################

SUBJECT_IDS = ['002', '003', '004', '005', '008', '012', '013', '016', '020', '021', '023', '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
PARCELLATION=Nparcels
# PERFORM_GSR=True
AUGMENTATION = 0  # Duplicate every X timepoints - KEEP AT ZERO FOR NO AUGMENTATION!!!!! DEFAULT
COMPUTE_TC_DTC_ONLY=False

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

    for subject_id in SUBJECT_IDS:
        subject_key = f"{subject_id}"

        if subject_key in data_all_cleaned:
            data_single = data_all_cleaned[subject_key]
            data_single = augment_data(data_single, AUGMENTATION)

            print(f"\nProcessing subject: {subject_key}")

            start_time = time.time()


            Oinfo_single = compute_Oinfo_aggregated_subject(
                data_single,
                subject_key,
                MASK=True,
                m=3,
                PERFORM_GSR=False, #Recently added as an option
                COMPUTE_TC_DTC_ONLY=False, #Recently added as an option
                save=True,
                output_folder=OUTPUT_FOLDER
            )

            Oinfo_single = compute_Oinfo_aggregated_subject(
                    data_single,
                    subject_key,
                    MASK=True,
                    m=3,
                    PERFORM_GSR=True, #Recently added as an option
                    COMPUTE_TC_DTC_ONLY=False, #Recently added as an option
                    save=True,
                    output_folder=OUTPUT_FOLDER
                )
            end_time = time.time()

            print(f"Time taken for {subject_key}: {end_time - start_time:.2f} seconds")
        else:
            print(f"Subject {subject_key} not found in data")


##### LEGACY
# def process_session(session_key, data_dict, Pcx, m, mask):
#     print(f'\nSession: {session_key}')
#     ts_list = []
#     for run_key in data_dict[session_key].keys():
#         if not run_key.endswith('_'+str(Nparcels)):
#             continue

#         ts = data_dict[session_key][run_key]
#         print(f"Run {run_key} shape before z-scoring: {ts.shape}")

#         ts = zscore(ts, axis=0, nan_policy='omit')
#         ts_list.append(ts)

#     if len(ts_list) == 0:
#         print(f"{session_key}: missing runs → skipped")
#         return session_key, None
    
#     # concatenate runs 
#     ts_concat = np.concatenate(ts_list, axis=0)
#     print(f"{session_key}: concatenated shape {ts_concat.shape}") 

#     # compute Oinfo 
#     model_oinfo = hoi.metrics.Oinfo(ts_concat[:,:Nparcels]) # compute only for nparcels first regions and not 19 subcortical
#     Oinfo = model_oinfo.fit(minsize=m, maxsize=m)
    
#     if mask:
#         Oinfo = Oinfo.copy()
#         # mask poor region coverage and low variance region
#         region_stds = np.std(ts_concat[:,:Nparcels], axis=0)    # Compute variance for each region
#         zero_var_region = region_stds < VARIANCE_THRESHOLD    # Find regions with zero or very low variance

#         Pcx_mask = np.isin(COMBINATIONS, Pcx).any(axis=1)
#         bad_regions = np.where(zero_var_region)[0]
#         zero_var_mask = np.isin(COMBINATIONS, np.where(bad_regions)[0]).any(axis=1)

#         mask = Pcx_mask | zero_var_mask
#         Oinfo[mask] = np.nan

#     return session_key, Oinfo


# ################################################################################
# # COMPUTE AGGREGATED OINFO FOR A SUBJECT WITH SESSION PROCESSED IN PARALLEL
# ################################################################################

# def compute_Oinfo_aggregated_subject(data_dict, subj_key, mask=True, m=3, save=False, output_folder=OUTPUT_FOLDER):

#     print("\n=== Computing O-info for aggregated runs ===")

#     utils_subject = utils_all[subj_key]
#     Pcx = utils_subject['inds_to_NaN_NF'][PARCELLATION_KEY]-1

#     print(f"\nSubject: {subj_key}")

#     # Parallel sessions computation
#     results = Parallel(n_jobs=-1)(
#         delayed(process_session)(session_key, data_dict, Pcx, m, mask)
#         for session_key in data_dict.keys()
#     )

#     subj_results = dict(results)

#     for session_key, Oinfo in subj_results.items():

#         if save and Oinfo is not None:

#             if mask :
#                 method_label='Oinfo_Masked'
#             else :
#                 method_label='Oinfo'
#             parcel=f'Schaefer_{Nparcels}'
#             session= f"S{session_key[1:]}"
#             subject_label=f"{subj_key}GNV"

#             # Save computated Oinfo in file
#             subject_full_path = os.path.join(output_folder, method_label, parcel, subject_label, session)
#             os.makedirs(subject_full_path, exist_ok=True)

#             if mask :
#                 filename = f'Oinfo_single_aug{AUGMENTATION}_masked.hdf5'
#             else :
#                 filename = f'Oinfo_single_aug{AUGMENTATION}.hdf5'
#             filepath = os.path.join(subject_full_path, filename)

#             with h5py.File(filepath, 'w') as hf:
#                 hf.create_dataset(subject_label, data=np.array(Oinfo))

#             print(f"Saved Oinfo to: {filepath}")

#     print("\n=== OINFO FINISHED COMPUTING ===")

#     return subj_results