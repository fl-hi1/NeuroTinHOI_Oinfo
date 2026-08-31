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
main_folder='Katia_semester/Katia_Neurotin'

utils_dir = '/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = '/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

import utils_Oinfo.utils_preprocessing as utils 
import utils_Oinfo.utils_generic as utils_generic 

# Main package for computing O-inf
# https://github.com/brainets/hoi

import hoi  

#Parallel computing
from joblib import Parallel, delayed


Nparcels=200 # without the 19 subcortical

data_out = f'/media/RCPNAS/Data/{main_folder}/Cleaned' #'../../Cleaned' ##TODO change path appropriately
data_all = {}
pickle_files = glob.glob(os.path.join(data_out, '*_TC_Schaefer.pkl'))

for pf in pickle_files:
    subjID = os.path.basename(pf).split('GNV_TC_Schaefer.pkl')[0]
    with open(pf, 'rb') as f:
        data_all[subjID] = pickle.load(f)
pickle_file = os.path.join(data_out, 'rsfMRI_utils.pkl')
with open(pickle_file, 'rb') as f:
    rsfMRI_utils=pickle.load(f)

#Removing indexes with poor coverage
enhanced_results = utils.process_and_save_masked_oinfo(
    sessions_to_process=['V01', 'V02', 'V03', 'V04', 
                         'V05', 'V06', 'V07', 'V08', 
                         'V09', 'V10', 'V11', 'V12', 
                         'V13', 'V14', 'V15'], 
    parcellation=Nparcels
)








