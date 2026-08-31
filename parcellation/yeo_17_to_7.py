"""
Yeo-7 and Yeo-17 network loading utilities with coordinate-based mapping.
"""
import os
import pickle
import pandas as pd
import numpy as np


def load_yeo(yeo=7,  Nregions = 200):
    """Load Yeo networks for a given parcellation size.
    
    Parameters:
    -----------
    yeo : int
        Yeo network type (7 or 17).
    
    Returns:
    --------
    yeoOrder : array
        List of network assignments for each region (index order).
    yeoROIs : array
        List of ROI assignments for each region (network ids).
    yeo_net : dict
        Dictionary mapping network names to their corresponding indices.
    rsfMRI_utils : dict
        Utility dictionary (loaded from pickle).
    """
    data_out = '/media/RCPNAS/Data/NeuroTin_HOI/Cleaned/rsfMRI'
    pickle_file = os.path.join(data_out, 'rsfMRI_utils.pkl')
    
    with open(pickle_file, 'rb') as f:
        rsfMRI_utils = pickle.load(f)

    if yeo not in [7, 17]:
        raise NotImplementedError("Only Yeo 7 and 17 networks are implemented.")
    
    if yeo == 7:
        """Load Yeo 7 networks for a given parcellation size."""
        yeoOrder = rsfMRI_utils['yeo7'][Nregions]['yeoOrder'] - 1
        yeoROIs = rsfMRI_utils['yeo7'][Nregions]['yeoROIs'] - 1
        yeoROIs[-3:] = [7, 7, 7]
        yeoOrder = yeoOrder[:Nregions]
        yeoROIs = yeoROIs[:Nregions]
        yeo_net = {'VIS': 0, 'SM': 1, 'DA': 2, 'VA': 3, 'L': 4, 'FP': 5, 'DMN': 6}
        return yeoOrder, yeoROIs, yeo_net, rsfMRI_utils
    
    elif yeo == 17:
        """Load Yeo 17 networks using matched_labels_exact.csv mapping."""
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(script_dir, f"matched_labels_exact_{Nregions}.csv")
        
        if os.path.exists(csv_path):
            df_mapping = pd.read_csv(csv_path)
            labels_from_csv = [lbl.split("_", 1)[1] for lbl in df_mapping["label_df2"]]
            networks_from_csv = np.array([r.split('_')[1] for r in labels_from_csv])
            
            # Define network order
            yeo_order_17 = [
                "VisCent", "VisPeri", "SomMotA", "SomMotB",
                "DorsAttnA", "DorsAttnB", "SalVentAttnA", "SalVentAttnB",
                "LimbicB", "LimbicA", "ContA", "ContB", "ContC",
                "DefaultA", "DefaultB", "DefaultC", "TempPar"
            ]
            
            name_to_id_mapping = {name: idx for idx, name in enumerate(yeo_order_17)}
            yeoROIs = np.array([name_to_id_mapping[n] for n in networks_from_csv], dtype=int)
            yeoOrder = np.arange(len(yeoROIs))
            yeo_net = name_to_id_mapping
            
            return yeoOrder, yeoROIs, yeo_net, rsfMRI_utils
        else:
            raise FileNotFoundError(f"matched_labels_exact.csv not found at {csv_path}")
