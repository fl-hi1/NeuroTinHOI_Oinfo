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
import sys

# Scientific and I/O libraries
import numpy as np
from scipy.io import loadmat
from scipy.stats import zscore
import pickle
import pandas as pd
import hoi  

#Parallel computing
from joblib import Parallel, delayed

# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Aggiungi la sottocartella utils dentro la parent
main_folder='Eva_Semester/Eva_Neurotin'
utils_dir = '/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = '/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0, utils_Oinfo)

# Main package for computing O-inf
# https://github.com/brainets/hoi


# Main Code to compute O-information # For details look at the hoi package main page
def compute_Oinfo(data, 
                  session=None, 
                  parcellation=None, 
                  timepoints=None, 
                  m=3, 
                  n_jobs=-1):
    if session is None or parcellation is None:
        raise ValueError("You must provide both 'session' and 'parcellation'")

    # Sanity check to see the number of timepoints of data
    if not isinstance(data, dict):
        print("Number of timepoints:", data.shape[0])
        print("Number of regions:", data.shape[1])

    def process_subject(subject_key, ts):
        ts = ts[:, :parcellation] ###IMPORTANT: I am already setting the parcellation
        ts = zscore(ts, axis=0)
        print('Data shape before computing Oinfo for subject', subject_key, ':', ts.shape)
        model_oinfo = hoi.metrics.Oinfo(ts)
        Oinfo = model_oinfo.fit(minsize=m, maxsize=m)
        return subject_key, Oinfo 

    # Multiple subjects
    if isinstance(data, dict):
        session_parcellation = f"{session}_{parcellation}"
        results = Parallel(n_jobs=n_jobs)(
            delayed(process_subject)(subject_key, sessions[session_parcellation])
            for subject_key, sessions in data.items()
            if session_parcellation in sessions
        )
        Oinfo = OrderedDict()
        for subject_key, oinfo in results:
            Oinfo[subject_key] = oinfo
        return Oinfo

    # Single subject
    else:
        ts = data
        ts = ts[:, :parcellation]
        ts = zscore(ts, axis=0)
        print('Data shape before computing Oinfo:', ts.shape)
        model_oinfo = hoi.metrics.Oinfo(ts)
        Oinfo = model_oinfo.fit(minsize=m, maxsize=m)

        return Oinfo


###############################################################################
# REMOVE NaN VALUES
###############################################################################
def remove_none_values(data_dict, dict_name="Data"):
    """
    Remove Nan values from computed matrices and report what was removed
    """
    print(f"=== CLEANING {dict_name.upper()} ===")
    
    if isinstance(data_dict, dict):

        # For dictionaries (multiple subjects)
        original_count = len(data_dict)
        cleaned_dict = {}
        removed_subjects = []
        
        for subject_id, values in data_dict.items():
            if values is not None and not (isinstance(values, np.ndarray) and np.any(np.isnan(values))):
                cleaned_dict[subject_id] = values
            else:
                removed_subjects.append(subject_id)
        
        print(f"Original subjects: {original_count}")
        print(f"Valid subjects: {len(cleaned_dict)}")
        print(f"Removed subjects: {len(removed_subjects)}")
        if removed_subjects:
            print(f"Removed subject IDs: {removed_subjects}")
        return cleaned_dict
    else:
        # For single arrays/matrices
        if data_dict is None:
            print("Data is None - cannot process")
            return None
        elif isinstance(data_dict, np.ndarray):
            if np.any(np.isnan(data_dict)):
                print("Found NaN values in the matrix")
                data_dict = data_dict[~np.isnan(data_dict).any(axis=1)]
                return data_dict
            else:
                print("No None/NaN values found")
                return data_dict
        else:
            print("Data appears to be valid")
            return data_dict


################################################################################
# AUGMENTATION  - factor !=1 is only for debug purposes!
################################################################################
def augment_data(data, factor):
    """
    Augment data by duplicating a timepoint every 'factor' timepoints.
    Setting factor = 1 allows the computation of the "normal" Oinfo, whereas 
    multiplying by a factor different than 1 is only for debug purposes
    --> Use factor = 1 for regular computations
    """
    if factor < 1:
        return data  # No augmentation needed
    augmented_data = []
    n_timepoints = data.shape[0]

    for i in range(n_timepoints):
        augmented_data.append(data[i, :])
        if (i + 1) % factor == 0:
            augmented_data.append(data[i, :])  # duplicate the timepoint

    return np.array(augmented_data)


