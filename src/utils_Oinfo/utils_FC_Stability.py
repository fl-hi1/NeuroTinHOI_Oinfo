import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import pearsonr

# SESSIONS = ['S01','S02', 'S03', 'S04', 'S05', 'S06', 'S07', 'S08', 'S09', 'S10', 'S11', 'S12', 'S13', 'S14', 'S15'] 
# SUBJECT_IDS = ['002', '003', '004', '005', '008', '012', '013', '016', '020', '021', '023', '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
# subjects = [f'{subj}GNV'for subj in SUBJECT_IDS]

################################################################################################
#  Intersession variability
################################################################################################

def safe_corr(a, b):
    mask = ~np.isnan(a) & ~np.isnan(b)
    if np.sum(mask) < 10:
        return np.nan
    return pearsonr(a[mask], b[mask])[0]

def intersession_variability(base_dir, session1, session2=None, subjects=subjects):
    '''
    Compute intersession variability if session2 not None, else compute split session variability
    Parameters:
        base_dir (str): path to Oinfo results
        session1 (str): session identifier ex. 'S01'
        session2 (str): session identifier, if None variability computed on split of session1
    Returns:
        intersession_corr (dict): variability for 'Red' and 'Syn'
    '''
    intersession_corr = {'Red': [],'Syn': []}
    for subj in subjects:
        if session2 == None :
            file_0 = f'{base_dir}/{subj}/{session1}/Oinfo_split0_masked.hdf5'
            with h5py.File(file_0, "r") as f:
                Oinfo_subj0 = f[subj][:]

            file_1 = f'{base_dir}/{subj}/{session1}/Oinfo_split1_masked.hdf5'
            with h5py.File(file_1, "r") as f:
                Oinfo_subj1 = f[subj][:]
        else :
            file_0 = f'{base_dir}/{subj}/{session1}/Oinfo_single_aug0_masked.hdf5'
            with h5py.File(file_0, "r") as f:
                Oinfo_subj0 = f[subj][:]

            file_1 = f'{base_dir}/{subj}/{session2}/Oinfo_single_aug0_masked.hdf5'
            with h5py.File(file_1, "r") as f:
                Oinfo_subj1 = f[subj][:]

        # Redundancy
        pos_mask = (Oinfo_subj0 > 0) & (Oinfo_subj1 > 0)
        corr_pos = safe_corr(Oinfo_subj0[pos_mask], Oinfo_subj1[pos_mask])

        # Synergy
        neg_mask = (Oinfo_subj0 < 0) & (Oinfo_subj1 < 0)
        corr_neg = safe_corr(Oinfo_subj0[neg_mask], Oinfo_subj1[neg_mask])

        print(f"{subj} | red: {corr_pos}, syn: {corr_neg}")

        intersession_corr['Red'].append(corr_pos)
        intersession_corr['Syn'].append(corr_neg)
        
    return intersession_corr

def plot_split_session_var(corr, title):
    '''
    Box plot of variability
    Parameters:
        corr (dict): correlation for 'Red' and 'Syn'
        title (str): title of plot
    '''
    data = [corr['Red'],corr['Syn']]

    plt.figure(figsize=(6, 5))
    box = plt.boxplot(data, tick_labels=['Redundancy', 'Synergy'], patch_artist=True, widths=[0.5,0.5])

    colors = ['indianred', 'skyblue']
    for box, color in zip(box['boxes'], colors):
        box.set_facecolor(color)

    for i, vals in enumerate(data, start=1):
        x = np.random.normal(i, 0.05, size=len(vals))
        plt.scatter(
            x, vals,
            color='black',
            alpha=0.8,
            zorder=10,
            s =10
        )

    plt.ylabel('Pearson correlation')
    plt.title(title)

    plt.grid(axis='y', alpha=0.5)
    plt.show()

################################################################################################
#  plot boxes 
################################################################################################

def plot_boxes(correlations, title, ylabel='Correlation with FC', sessions=SESSIONS):
    '''
    Plot sessions box plot
    Parameters:
        correlations (dict): values
        title (str): title of plot
        ylabel (str): ylabel of plot
        sessions (list): sessions to plot 
    '''
    plt.figure(figsize=(20, 6))

    positions = []
    data = []
    labels = []

    offset = 0.3  

    for i, session in enumerate(sessions):
        red_vals = correlations[session]['Red']
        syn_vals = correlations[session]['Syn']
        
        #position
        pos_red = i * 2
        pos_syn = i * 2 + offset

        positions.extend([pos_red, pos_syn])
        data.extend([red_vals, syn_vals])
        labels.extend([f"{session}\nRed", f"{session}\nSyn"])

    bp = plt.boxplot(data, positions=positions, widths=0.25, patch_artist=True)

    for i, box in enumerate(bp['boxes']):
        if i % 2 == 0:
            box.set_facecolor('tomato')  #red
        else:
            box.set_facecolor('skyblue')  #syn

    plt.xticks(
        [i * 2 + offset / 2 for i in range(len(sessions))],
        sessions,
        rotation=45
    )

    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.5)

    legend_elements = [
        Patch(facecolor='red', label='Redundancy'),
        Patch(facecolor='skyblue', label='Synergy')
    ]
    plt.legend(handles=legend_elements)

    plt.tight_layout()
    plt.show()