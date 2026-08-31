import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from itertools import combinations_with_replacement
from utils_Oinfo.utils_preprocessing import build_network_database
from scipy.stats import pearsonr
from matplotlib.patches import Ellipse

SUBJECT_IDS = ['002', '003', '004', '005', '008', '012', '013', '016', '020', '021', '023', '025', '026', '034', '037', '041', '043', '048', '049', '054', '056']
SUBJECTS =  [sub+'GNV' for sub in SUBJECT_IDS]
sessions = ['S01','S02', 'S03', 'S04', 'S05', 'S06', 'S07', 'S08', 'S09', 'S10', 'S11', 'S12', 'S13', 'S14', 'S15']

################################################################################################
#  Compute score correlations, session level
################################################################################################

def scores_correlation_sessions(scores, selected_networks, oinfo, yeo_rois, yeo_net,sessions=sessions):
    '''
    Compute correlation session wise bewteen oinfo mean and THI scores
    Parameters:
        scores (list): THI scores 
        selected_networks (list): triplets of networks
        oinfo (dict): oinfo
        sessions (list): correlations for each networks, each sessions
    '''
    scores_corr = {}
    scores_series = pd.Series(scores, index=SUBJECTS)
    for triplet in selected_networks:
        triplet_key = "-".join(sorted(triplet))
        print(triplet_key)

        df = build_network_database(oinfo,yeo_rois, yeo_net, triplet)  
        df = df[df.Metric == 'Syn']
        df = df[(df['Networks']==triplet_key)]

        scores_corr[triplet_key] = {}
        for session in sessions:
            proportions = df[df['Session']==session][['Subject','Value']]

            aligned_scores = scores_series.reindex(proportions['Subject'].values)
            
            mask = ~np.isnan(proportions['Value'].values) & ~np.isnan(aligned_scores.values)

            print(f'Nb valid subject {np.sum(mask)}')
            c = np.corrcoef(proportions['Value'].values[mask], aligned_scores[mask] )
            scores_corr[triplet_key][session] = c[0,1]
    return scores_corr


################################################################################################
#  Compute correlations with deltas
################################################################################################

def scores_correlation(scores, network, df, session1, session2):
    '''
    Compute correlation between oinfo deltas (session1 - session2) and scores deltas (Early/Late - Baseline)
    Parameters:
        scores (list): THI score deltas
        network (str): keeping only triplets with one region part of network
        df (dict): oinfo df from build database
        session1 (str): session indentifier ex.'S15'
        session2 (str):  session identifier ex. 'S01'
    Returns:
        (tuple) : correlartion value, p-value, oinfo delta (valid), score delta (valid)
    '''
    df = df[df['Networks'].str.contains(network, na=False)]
    df_sess1 = df[df['Session']==session1].groupby('Subject')['Value'].mean()
    df_sess2 = df[df['Session']==session2].groupby('Subject')['Value'].mean()

    oinfo_diff = (df_sess1.subtract(df_sess2).reset_index(name='Value'))

    aligned_scores = scores.reindex(oinfo_diff['Subject'].values)
    
    mask = ~np.isnan(oinfo_diff['Value'].values) & ~np.isnan(aligned_scores.values)

    oinfo_diff_masked = oinfo_diff[mask].reset_index(drop=True)
    scores_masked = aligned_scores[mask].reset_index(drop=True)

    print(f'Nb valid subject {np.sum(mask)}')
    cor, pval = pearsonr(oinfo_diff_masked['Value'].values, scores_masked.values)
    return cor, pval, oinfo_diff_masked, scores_masked

def compute_network_correlations(networks, scores_diff_early, scores_diff_late,
                                df, session1='S15', session2='S01', subjects=SUBJECTS):
    """
    Calls scores_correlation that compute correlation between oinfo deltas and scores deltas
    Collect results of early/late in a same dict for easy plotting/manipulation of results.
    Parameters:
        networks (list): list of networks of interest
        scores_diff_early (list): THI delta early
        score_diff_late (list): THI delta late
        df (df): database of all triplets
        session1 (str): session indentifier ex.'S15'
        session2 (str): session indentifier ex.'S01'
        subjects (list): selected subjects
    Returns:
        results (dict): results[network] is dict with:
            - corr coef early/late,
            - p_value early/late, 
            - x early/late, 
            - y early/late
    """

    df = df[df.Metric == 'Syn']
    df = df[df['Subject'].isin(subjects)]

    scores_diff_early = pd.Series(scores_diff_early, index=SUBJECTS)
    scores_diff_early = scores_diff_early[scores_diff_early.index.isin(subjects)]
    
    scores_diff_late = pd.Series(scores_diff_late, index=SUBJECTS)
    scores_diff_late = scores_diff_late[scores_diff_late.index.isin(subjects)]

    results = {}
    for network in networks:
        cor_early, pval_early, x_early, y_early = scores_correlation(
            scores_diff_early, network, df, session1, session2)
        cor_late, pval_late, x_late, y_late = scores_correlation(
            scores_diff_late, network, df, session1, session2)
        results[network] = dict(
            cor_early=cor_early, pval_early=pval_early, x_early=x_early.Value.values, y_early=y_early.values,
            cor_late=cor_late,   pval_late=pval_late,   x_late=x_late.Value.values,   y_late=y_late.values,
        )
    return results


################################################################################################
#  Plotting correlations
################################################################################################

def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', **kwargs):
    '''
    Adds confidence ellipse to correlation plot
    '''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 2:
        return None 
    
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width  = 2 * n_std * np.sqrt(vals[0])
    height = 2 * n_std * np.sqrt(vals[1])

    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=theta,
        facecolor=facecolor,
          **kwargs)
    
    ax.add_patch(ellipse)
    return ellipse

def plot_network_correlations(title, networks, results, value='proportion', session1='S15', session2='S01', ellipse=False):
    '''
    Plot correlations of networks with early anf late scores
    Parameters:
        title (str): title of plot
        networks (list): networks correlations to plot
        results (dict): results of correlation (contaigning all networks, early and late)
        value (str): 'proportion' or 'value' (used for plotting rigth label)
        session1 (str): session indentifier ex.'S15' (used for plotting rigth label)
        session2 (str): session indentifier ex.'S01' (used for plotting rigth label)
        ellipse (bool): if True adds ellipses to correlations
    '''
    n_rows = 2   # Early / Late
    n_cols = len(networks)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 12), squeeze=False)

    for j, network in enumerate(networks):
        r = results[network]

        for row, (x, y, cor, pval, score_label) in enumerate([
            (r['x_early'], r['y_early'], r['cor_early'], r['pval_early_corr'], 'Early'),
            (r['x_late'],  r['y_late'],  r['cor_late'],  r['pval_late_corr'],  'Late'),
        ]):
            ax = axes[row, j]
            sns.regplot(x=x, y=y, ax=ax, scatter_kws={"s": 60, "alpha": 0.8})
            if ellipse:
                confidence_ellipse(x, y, ax, n_std=2, edgecolor='red', linewidth=2, linestyle='--')
            ax.set_title(f'{network} {score_label}\nr = {cor:.3f}, pval = {pval:.3f}', fontsize=20)
            ax.set_xlabel(f'Oinfo {value} {session1} - {session2}', fontsize=15)
            ax.set_ylabel(f'Score {score_label} - Baseline', fontsize=15)
            ax.grid(alpha=0.5)

    plt.tight_layout()
    fig.suptitle(title, y=1.05, fontsize=20)
    plt.show()



################################################################################################
#  Plotting correlations
################################################################################################

def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', **kwargs):
    '''
    Adds confidence ellipse to correlation plot
    '''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 2:
        return None 
    
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width  = 2 * n_std * np.sqrt(vals[0])
    height = 2 * n_std * np.sqrt(vals[1])

    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=theta,
        facecolor=facecolor,
          **kwargs)
    
    ax.add_patch(ellipse)
    return ellipse

def plot_network_correlations(title, networks, results, value='proportion', session1='S15', session2='S01', ellipse=False):
    '''
    Plot correlations of networks with early anf late scores
    Parameters:
        title (str): title of plot
        networks (list): networks correlations to plot
        results (dict): results of correlation (contaigning all networks, early and late)
        value (str): 'proportion' or 'value' (used for plotting rigth label)
        session1 (str): session indentifier ex.'S15' (used for plotting rigth label)
        session2 (str): session indentifier ex.'S01' (used for plotting rigth label)
        ellipse (bool): if True adds ellipses to correlations
    '''
    n_rows = 2   # Early / Late
    n_cols = len(networks)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 12), squeeze=False)

    for j, network in enumerate(networks):
        r = results[network]

        for row, (x, y, cor, pval, score_label) in enumerate([
            (r['x_early'], r['y_early'], r['cor_early'], r['pval_early_corr'], 'Early'),
            (r['x_late'],  r['y_late'],  r['cor_late'],  r['pval_late_corr'],  'Late'),
        ]):
            ax = axes[row, j]
            sns.regplot(x=x, y=y, ax=ax, scatter_kws={"s": 60, "alpha": 0.8})
            if ellipse:
                confidence_ellipse(x, y, ax, n_std=2, edgecolor='red', linewidth=2, linestyle='--')
            ax.set_title(f'{network} {score_label}\nr = {cor:.3f}, pval = {pval:.3f}', fontsize=20)
            ax.set_xlabel(f'Oinfo {value} {session1} - {session2}', fontsize=15)
            ax.set_ylabel(f'Score {score_label} - Baseline', fontsize=15)
            ax.grid(alpha=0.5)

    plt.tight_layout()
    fig.suptitle(title, y=1.05, fontsize=20)
    plt.show()