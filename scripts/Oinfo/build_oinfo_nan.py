import os
import sys
import glob
import pickle
import numpy as np
import argparse
from itertools import combinations, permutations

# Add paths
sys.path.append('..')

main_dir='NeuroTin_HOI'
utils_dir = f'/media/RCPNAS/Data/{main_dir}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)
utils_Oinfo = f'/media/RCPNAS/Data/{main_dir}/Code/HOI/utils/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0, utils_Oinfo)

import utils_Oinfo.utils_FC_comparison as utils
from utils_Oinfo.utils_build_oinfo import * 

if __name__ == "__main__":
    

    # Configuration
    PARCELLATION = 100
    GSR=True

    SESSIONS = ['01','02','03','04','05','06','07','08','09','10','11','12','13','14','15']
    SESSIONS_RS = [f'V{s}' for s in SESSIONS]
    SESSIONS_NF = [f'S{s}' for s in SESSIONS]

    BASE_DIR = f'/media/RCPNAS/Data/{main_dir}/Results/WP2/06_Oinfo/WP2/Oinfo_Masked/Schaefer_{PARCELLATION}'
    OUTPUT_DIR = f'/media/RCPNAS/Data/{main_dir}/Results/WP2/06_Oinfo/WP2/Oinfo_Masked/Schaefer_{PARCELLATION}'

    OUTPUT_PATH = os.path.join(OUTPUT_DIR, f'NF_oinfo_GSR.pkl')
    print(f'Output path: {OUTPUT_PATH}')

    # Build or load database
    if not os.path.exists(OUTPUT_PATH):
        print("Building new database...\n")
        oinfo_database = build_oinfo_database(
            base_dir=BASE_DIR,
            sessions=SESSIONS_NF,
            projected=False, ##change here!!!
            parcellation=PARCELLATION,
            output_path=OUTPUT_PATH,       # os.path.join(OUTPUT_DIR, f'oinfo_nan_handling.pkl'),

            GSR=True,
            fill_nan='NaN'
        )

    else:
        print("Loading existing database...\n")
        oinfo_database = load_oinfo_database(OUTPUT_PATH)