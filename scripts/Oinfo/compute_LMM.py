import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import jax
import jax.numpy as jnp
#print(jax.devices())  # ora dovrebbe mostrare solo CPU

# Standard library imports
import sys
import os
import glob
from pathlib import Path

# Scientific and I/O libraries
import numpy as np
from scipy.io import loadmat
import pickle
import mat73
import h5py
from matplotlib import rcParams
# Set matplotlib font preferences
rcParams["font.family"] = ["DejaVu Serif"]
import pandas as pd
from joblib import Parallel, delayed
from itertools import product

import sys
sys.path.append('..')

from parcellation.yeo_17_to_7 import load_yeo
from utils_Oinfo.utils_linear_regression import *

def build_region_database(
    oinfo_data,
    *roi_indices,
    metrics=("Syn", "Red")
):
    """
    Build dataframe for 2+ networks.
    
    Parameters:
        oinfo_data (dict): oinfo or projected oinfo data.
        yeoROIs (list): ROI to network mapping.
        yeo_net (dict): network name to roi
        networks (list): Networks to include (2 or more).
        metrics (tuple): Metrics to include.
    Returns:
        (df): Columns: Subject, Session, Metric, Network_*, Network_Pair, Value, Median_Value
    """
    
    records = []
    
    for subject in oinfo_data:
        for session in oinfo_data[subject]:
            for metric in metrics:
                for (i,j,k) in product(*roi_indices):
                    value = oinfo_data[subject][session][metric][i][j][k]
                
                    rec = {
                        "Subject": subject,
                        "Session": session,
                        "Metric": metric,
                        "Value": value,
                        'Regions':"-".join(map(str, (i, j, k)))
                    }
                
                    records.append(rec)
    
    total_combinations = np.prod([len(r) for r in roi_indices])
    print(f"ROI combinations in block: {total_combinations}")
    
    return pd.DataFrame(records)

def process_region(args):
    i, j, k, grouped = args
    region_key = "-".join(map(str, (i, j, k)))
    print(f'LMM for region : {region_key}')

    #df_region = df_metric[df_metric.Regions == region_key].copy()
    df_region = grouped.get_group(region_key) if region_key in grouped.groups else None
    if df_region is None:
        print(f'{region_key} is None')
        return None

    df_region['Session'] = df_region['Session'].map(lambda ses: int(ses[1:]))

    try:
        model = smf.mixedlm("Value ~ Session", df_region, groups=df_region["Subject"]) 
        res = model.fit()

        value = df_region.groupby('Session')['Value'].mean().mean()
        return region_key, (res, value)
    except Exception:
        return None

def LMM_region_parallel(oinfo,networks ,yeo_rois, yeo_net, projected=False, metrics=['Red', 'Syn']):
    results = {metric: {} for metric in metrics}

    roiA = [i for i, v in enumerate(yeo_rois) if v == yeo_net[networks[0]]]
    roiB = [i for i, v in enumerate(yeo_rois) if v == yeo_net[networks[1]]]
    roiC = [i for i, v in enumerate(yeo_rois) if v == yeo_net[networks[2]]]
    roi_indices = [roiA, roiB, roiC]

    df = build_region_database(oinfo, *roi_indices)

    combinations = list(product(*roi_indices))
    for metric in metrics:
        print(f'Processing :{metric}')
        df_metric = df[df.Metric == metric].copy()
        df_metric = df_metric.dropna(subset=["Value", "Session", "Subject"])
        df_metric = df_metric.reset_index(drop=True)

        grouped = df_metric.groupby("Regions")
        
        outputs = Parallel(n_jobs=-1)(
            delayed(process_region)((i, j, k, grouped))
            for (i, j, k) in combinations
        )
        for out in outputs:
            if out is None:
                continue
            region_key, result = out
            results[metric][region_key] = result
    
    return results


def compute_save_lmm_region(networks,yeonumber,oinfo_NF_file,save_dir):
    '''
    Compute LMM on regions triplets for regions part of the networks triplets.
    Save in file '/media/RCPNAS/Data/Katia_semester/Katia_Neurotin/Results/WP2/LMM/netA_netB_netC.pkl'
    Parameters:
        networks (list of str): [netA, netB, netC]
    '''
    with open(oinfo_NF_file, 'rb') as f:
        oinfo = pickle.load(f)
        print("Loaded oinfo from", oinfo_NF_file)

    network_key = "-".join(networks)
    print(f'network_key : {network_key}')
    save_path = f'{save_dir}{network_key}.pkl'
    print(f'will save to path : {save_path}')
    yeo_order, yeo_rois, yeo_net, rsfMRI_utils = load_yeo(yeo=yeonumber, Nregions=200)
    results = LMM_region_parallel(oinfo, networks, yeo_rois, yeo_net)

    # Save to disk
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"  LMM results saved to: {save_path}") 