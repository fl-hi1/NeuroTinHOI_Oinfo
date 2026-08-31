import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import copy
import jax
import jax.numpy as jnp
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
# Set matplotlib font preferences
rcParams["font.family"] = ["DejaVu Serif"]

# Set device (Should print CPU)
print(jax.devices())  

# Standard library imports
import sys
import os
import glob
from pathlib import Path
import pandas as pd
import time
import sys
from contextlib import redirect_stdout

# Scientific and I/O libraries
import numpy as np
from scipy.io import loadmat
from scipy.stats import zscore
import pickle
import h5py

# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Aggiungi la sottocartella utils dentro la parent
main_folder='NeuroTin_HOI'
utils_dir = '/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = '/media/RCPNAS/Data/{main_folder}/Code/HOI/utils/utils_Oinfo'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

# Main package for computing O-inf
# https://github.com/brainets/hoi

import hoi  

#Parallel computing
from joblib import Parallel, delayed

from utils_Oinfo.utils_Oinfo_computation import compute_Oinfo,augment_data

##################### MAIN CODE TO COMPUTE O-INFO ############################

data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned' #'../../Cleaned' 
data_all = {}
pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))

for pf in pickle_files:
    subjID = os.path.basename(pf).split('GNV_TC_Schaefer.pkl')[0]
    with open(pf, 'rb') as f:
        data_all[subjID] = pickle.load(f)

pickle_file = os.path.join(data_out, 'rsfMRI/rsfMRI_utils.pkl')
with open(pickle_file, 'rb') as f:
    rsfMRI_utils=pickle.load(f)

Nparcels=200 # plus 19 subcortical
yeoOrder=rsfMRI_utils['yeo7'][Nparcels]['yeoOrder']-1 #ordering of the regions according to the Yeo Network
yeoROIs=rsfMRI_utils['yeo7'][Nparcels]['yeoROIs']-1 # Vector assigning each region to the corresponding yeo network
yeoROIs[-3:]=[7,7,7] #Setting subcortical regions to 0
# Assignment of each region ID to 7 canonical Yeo networks + subcortical
yeo_net = {'VIS': 0, 'SM': 1, 'DA': 2, 'VA': 3, 'L': 4, 'FP': 5, 'DMN': 6, 'SC': 7}

################################################################################
# REMOVE TIMEPOINTS WITH BAD Framewise Displacement
################################################################################

data_all_cleaned=copy.deepcopy(data_all)

for subj_file, sessions in data_all.items():
    
    # Extract subject ID from filename, eg: '008GNV_TC_Schaefer.pkl' -> '008GNV'
    subj_id = subj_file.split('_')[0]
    subj_id = subj_id + 'GNV'  
    
    for session_key, data in sessions.items():

        # Select only sessions with Nparcels = 200
        if not session_key.endswith('_'+str(Nparcels)):
            continue

        # Extract session ID from name e.g. 'V03_200' -> 'V03'
        session_id = session_key.split('_')[0]
        
        # Take timepoints to remove and convert them in int
        bad_timepoints = rsfMRI_utils['FDindices'].get(subj_id, {}).get(session_id, np.array([], dtype=int))
        bad_timepoints = bad_timepoints.astype(int)

        #Initialize with original data
        data_clean = data  

        if bad_timepoints.size > 0:
            # Keep all the timepoints but the ones in bad_timepoints
            mask = np.ones(data.shape[0], dtype=bool)
            mask[bad_timepoints] = False
            data_clean = data[mask, :]
            
        # Update the dataset
        data_all_cleaned[subj_file][session_key] = data_clean
        print(f"Subject {subj_file} Session: {session_key}: After Removing bad FD timepoints:", data_clean.shape)



################################################################################
# COMPUTE SPECIFIC SUBJECTS AND ONE SESSION
################################################################################

SESSION_NUMBER='V15' ### From V01 to V15 
SUBJECT_IDS = ['003' , '008', '012', '013', '016', '020', '021', '023', '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
PARCELLATION=Nparcels

augmentation = 0  # Duplicate every X timepoints - KEEP AT ZERO FOR NO AUGMENTATION!!!!! DEFAULT

log_path = f"/media/RCPNAS/Data/{main_folder}/Code/WP2/log_Oinfo_computation_{SESSION_NUMBER}.txt"

# Everything printed in this block goes into log.txt
with open(log_path, "w") as f:
    with redirect_stdout(f): # TODO import logging

        for subject_id in SUBJECT_IDS:
            subject_key = f"{subject_id}"
            if subject_key in data_all_cleaned:
                data_single = data_all_cleaned[subject_key].get(f"{SESSION_NUMBER}_{Nparcels}")
                data_single = augment_data(data_single, augmentation)
                
                print(f"\nProcessing subject: {subject_key}")
                # print(f"Data shape: {data_single.shape} after augmentation factor {augmentation}")
                # print(f"Data shape after augmentation for {subject_key}: {data_single.shape}")
                
                start_time = time.time()
                Oinfo_single = compute_Oinfo(data_single, session=SESSION_NUMBER, parcellation=PARCELLATION, m=3)
                end_time = time.time()
                print(f"Time taken for {subject_key}: {end_time - start_time:.2f} seconds and shape of Oinfo_single: {Oinfo_single.shape}")
            else:
                print(f"Subject {subject_key} not found in data")


    ################################################################################
    # SAVE RESULTS
    ################################################################################

            SAVE=True
            if(SAVE):
                output_folder=f'/media/RCPNAS/Data/{main_folder}/Results/WP2'
                method_label='Oinfo'
                parcel=f'Schaefer_{Nparcels}'
                session=SESSION_NUMBER

                # Check whether the output folder exists otherwise create it
                if os.path.exists(output_folder) == False:
                    os.mkdir(output_folder)
                full_path=os.path.join(output_folder, method_label, parcel, f'{subject_id}GNV', session)
                os.makedirs(full_path, exist_ok=True)

                # Check whether it has been created
                if os.path.exists(full_path):
                    print("Folder created correctly:", full_path)
                else:
                    print("Something went wrong!")
                
                # Single subject results
                if 'Oinfo_single' in globals() and Oinfo_single is not None:
                    print("\n=== SAVING SINGLE SUBJECT RESULTS ===")

                    subject_id = f"{subject_id}GNV"

                    # CREATE SUBJECT-SPECIFIC DIRECTORY STRUCTURE
                    subject_full_path = os.path.join(output_folder, method_label, parcel, subject_id, session)
                    os.makedirs(subject_full_path, exist_ok=True)
                    
                    # Save Oinfo_single
                    hf = h5py.File(os.path.join(subject_full_path, f'Oinfo_single_aug{augmentation}.hdf5'), 'w')
                    hf.create_dataset(subject_id, data=np.array(Oinfo_single))
                    hf.close()
                    print(f"Saved Oinfo_single to: {os.path.join(output_folder, method_label, parcel, subject_id, session, f'Oinfo_single_aug{augmentation}.hdf5')}")
                    
                else:
                    print("\n=== NO VALID DATA TO SAVE ===")
                    print("Oinfo_single is either not defined or is None")

#import mat73


# # ################################################################################
# # # COMPUTE AGGREGATED OINFO FOR MULTIPLE SESSIONS
# #  ################################################################################

# def compute_Oinfo_aggregated(data_dict, session_groups, parcellation=None, m=3):
#     """
#     Compute O-info on aggregated sessions sequentially.
#     Each session is z-scored individually, concatenated, and re-z-scored.
#     """

#     Oinfo_all = OrderedDict()

#     print("\n=== Computing O-info for aggregated session groups ===")
#     for subj_key, sessions in data_dict.items():
#         print(f"\nSubject: {subj_key}")
#         subj_results = {}
#         for group_name, session_list in session_groups.items():
#             ts_list = []
#             for sess in session_list:
#                 sess_key = f"{sess}_{parcellation}"
#                 if sess_key not in sessions:
#                     continue
#                 ts = sessions[sess_key]
#                 print(f"shape before z-scoring: {ts.shape}") # prints (320, 219)
#                 ts = zscore(ts, axis=0, nan_policy='omit')  # z-score each session
#                 ts_list.append(ts)

#             if len(ts_list) == 0:
#                 print(f"  {group_name}: missing sessions → skipped")
#                 subj_results[group_name] = None
#                 continue

#             print("shape of ts_list elements:", [ts.shape for ts in ts_list])
#             ts_concat = np.concatenate(ts_list, axis=0)
#             # ts_concat = zscore(ts_concat, axis=0, nan_policy='omit')  # re-zscore
#             # ts_concat = ts_concat.T  # shape (n_regions, n_timepoints)

#             print(f"  {group_name}: concatenated shape {ts_concat.shape}")
#             model_oinfo = hoi.metrics.Oinfo(ts_concat) # takes shape (n_timepoints, n_regions)
#             Oinfo = model_oinfo.fit(minsize=m, maxsize=m)
#             subj_results[group_name] = Oinfo

#         Oinfo_all[subj_key] = subj_results
#         for group_name, Oinfo_data in Oinfo_all[subj_key].items():
#             if Oinfo_data is None:
#                 print(f"  {group_name}: Oinfo is None")
#             else:
#                 print(f"  {group_name}: Oinfo shape {Oinfo_data.shape}")
#         for group_name, Oinfo_data in Oinfo_all[subj_key].items():
#             if Oinfo_data is not None:
#                 print(f"  {group_name}: Oinfo values (first 5): {Oinfo_data.flatten()[:5]}")

#     return Oinfo_all

# ################################################################################
# # COMPUTE ALL SUBJECTS AND AGGREGATED SESSIONS
# ################################################################################

# # Define session triplet groups
# SESSION_GROUPS = {
#     # 'G1_V01-V04': ['V01', 'V02', 'V03', 'V04']
#     # 'G2_V05-V09': ['V05', 'V06', 'V08', 'V09']
#     # 'G3_V12-V15': ['V12', 'V13', 'V14', 'V15']
#     # 'G2_V03-V04': ['V03', 'V04']
#     # 'G3_V05-V06': ['V05', 'V06']
#     # 'G4_V08-V09': ['V08', 'V09']
#     # 'G5_V10-V11': ['V10', 'V11']
#     # 'G6_V12-V13': ['V12', 'V13']
#     # 'G7_V14-V15': ['V14', 'V15']
#     # 'G1_V02-V04': ['V02', 'V04']
#     # 'G2_V05-V06': ['V05', 'V06']
#     # 'G1_V04-V06' : ['V04', 'V05', 'V06']
#     # 'G2_V07-V09': ['V07', 'V08', 'V09']
#     # 'G3_V10-V12': ['V10', 'V11', 'V12']
#     'G4_V13-V15': ['V13', 'V14', 'V15']
#     # 'G0_V01-V03' : ['V01', 'V03'],
# }

# SUBJECT_IDS = [ '002', '003', '004', '005', '008', '012', '013', '016', '020', '021', '023',
#                '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
# PARCELLATION = Nparcels
# M = 3

# for subject_id in SUBJECT_IDS:
#     subject_key = f"{subject_id}"
#     if subject_key not in data_all_cleaned:
#         print(f"Subject {subject_key} not found in data")
#         continue

#     subj_data = data_all_cleaned[subject_key]
#     print(f"\n=== Processing subject: {subject_key} ===")

#     start_time = time.time()
#     subj_results = compute_Oinfo_aggregated(
#         {subject_key: subj_data},       # only this subject
#         session_groups=SESSION_GROUPS,
#         parcellation=PARCELLATION,
#         m=M
#     )
#     end_time = time.time()
#     print(f"Time taken for {subject_key}: {end_time - start_time:.2f} seconds")

#     subj_oinfo = subj_results.get(subject_key, {})
#     subj_oinfo = {k: v for k, v in subj_oinfo.items() if v is not None}

#     if len(subj_oinfo) == 0:
#         print(f"No valid aggregated data for {subject_key}")
#         continue

#     ###############################################################################
#     # SAVE RESULTS
#     ################################################################################

#     SAVE = True
#     if SAVE:
#         output_folder = '/media/RCPNAS/Data/Eva_Semester/Eva_Neurotin/Results/WP2'
#         method_label = 'Oinfo'
#         parcel = f'Schaefer_{Nparcels}'
#         subject_label = f"{subject_id}GNV"

#         for group_name, Oinfo_data in subj_oinfo.items():
#             if Oinfo_data is None:
#                 continue

#             # Path: /Results/WP2/Oinfo/Schaefer_200/{subject}/G1_V01-V03/
#             group_path = os.path.join(output_folder, method_label, parcel, subject_label, group_name)
#             os.makedirs(group_path, exist_ok=True)

#             file_path = os.path.join(group_path, 'Oinfo_group_0.hdf5')
#             with h5py.File(file_path, 'w') as hf:
#                 hf.create_dataset(subject_label, data=np.array(Oinfo_data))

#             print(f"Saved {subject_label} → {group_name} → {file_path}")

# print("\n=== DONE: All subjects processed and saved ===")
