import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import squareform
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from matplotlib import patches
from matplotlib.colors import TwoSlopeNorm
import sys
from matplotlib.patches import Patch
import networkx as nx
from matplotlib import rcParams

utils_dir = '/media/RCPNAS/Data/{main_folder}/Code/HOI'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo='/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_Oinfo not in sys.path:
    sys.path.insert(0,utils_Oinfo)

from utils_Oinfo.utils_generic import *
from utils_Oinfo.utils_preprocessing import *
from utils_Oinfo.utils_proportion_over_time import *


def plot_oinfo_intersubject_variability(all_oinfo_data:dict, 
                                        sessions:list=['V01', 'V15']):
    """
    Plot intersubject variability for O-info data.
    Inputs:
        all_oinfo_data (dict): Nested dictionary with O-info data for all subjects and sessions.
        sessions (list): List of session identifiers to process.
    Output: 
        Plots the correlation between subject among different sessions
    """
    
    sns.set_style("whitegrid")
    df_var = []
    v_max = 0.8
    v_min = -0.1
    
    for sess in sessions:
        print(f"\nComputing correlations for session {sess}...")
        
        data_sources = {
            # 'O-info': all_oinfo_data[sess]['Oinfo_all'],
            'Red': all_oinfo_data[sess]['Red'],
            'Syn': all_oinfo_data[sess]['Syn']
        }
        
        for modality, src in data_sources.items():
            subj_ids = list(src.keys())
            print(f"  {modality}: {len(subj_ids)} subjects")
            
            # Flatten upper triangular matrices
            mats_flat = {sid: upper_tri_flat(src[sid]) for sid in subj_ids}
            
            # Compute pairwise correlations
            n_pairs = 0
            for s1, s2 in combinations(subj_ids, 2):
                a, b = mats_flat[s1], mats_flat[s2]
                
                # Create mask for valid (non-NaN) values in both subjects
                mask = ~np.isnan(a) & ~np.isnan(b)
                if mask.sum() < 5:  # Need at least 5 valid pairs
                    print('Warning! very few values available')
                
                # Compute correlation
                corr_val = np.corrcoef(a[mask], b[mask])[0, 1]
                
                if not np.isnan(corr_val):
                    df_var.append({
                        'session': sess, 
                        'modality': modality, 
                        'corr': corr_val,
                        'subject_pair': f"{s1}_{s2}",
                        'n_valid_edges': mask.sum()
                    })
                    n_pairs += 1
            
            print(f"Valid correlations: {n_pairs}")
    
    df_var = pd.DataFrame(df_var)
    
    # Create the plot
    fig, axes = plt.subplots(1, len(sessions), figsize=(5*len(sessions), 6), sharey=True)
    if len(sessions) == 1:
        axes = [axes]
    
    # Use a color palette
    palette = ['indianred', 'skyblue']
    # Personalize the colors
    palette_dict = {
        'Syn': palette[0],
        'Red': palette[1]
    }

    for i, sess in enumerate(sessions):
        print(df_var.keys())

        sess_data = df_var[df_var['session'] == sess]
        
        if sess_data.empty:
            axes[i].text(0.5, 0.5, f'No data for {sess}', 
                        transform=axes[i].transAxes, ha='center', va='center')
            axes[i].set_title(sess, fontsize=14, fontweight='bold')
            continue
        
        # Box plot
        sns.boxplot(
            x='modality', y='corr', data=sess_data,
            palette=palette_dict, ax=axes[i], showfliers=True
        )
        
        # Strip plot
        sns.stripplot(
            x='modality', y='corr', data=sess_data,
            color='black', alpha=0.4, ax=axes[i], 
            jitter=0.2, size=4
        )
        
        axes[i].set_title(f'{sess}', fontsize=20, fontweight='bold')
        axes[i].set_ylabel('Pairwise Pearson correlation' if i == 0 else '', size=18)
        axes[i].set_xlabel('')
        axes[i].tick_params(axis='x', rotation=45, labelsize=16)
        axes[i].tick_params(axis='y', labelsize=16)
        axes[i].set_ylim(v_min, v_max)
        axes[i].grid(True, linestyle='--', alpha=0.3)
        # Add limits to y-axis
        # axes[i].set_ylim(-0.15, 0.6)
        
        # Add sample size annotations
        for j, modality in enumerate(sess_data['modality'].unique()):
            n_pairs = len(sess_data[sess_data['modality'] == modality])
            axes[i].text(j, axes[i].get_ylim()[1] * 0.95, f'n={n_pairs}', 
                        ha='center', va='top', fontsize=9, 
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    fig.suptitle('O-info Intersubject Variability', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plt.show()
    
    # Print summary statistics   
    for sess in sessions:
        print(f"\nSession {sess}:")
        sess_data = df_var[df_var['session'] == sess]
        
        if sess_data.empty:
            print("  No data available")
            continue
            
        for modality in sess_data['modality'].unique():
            mod_data = sess_data[sess_data['modality'] == modality]['corr']
            print(f"  {modality}:")
            print(f"    Mean correlation: {mod_data.mean():.3f} ± {mod_data.std():.3f}")
            print(f"    Range: [{mod_data.min():.3f}, {mod_data.max():.3f}]")
            print(f"    Median: {mod_data.median():.3f}")
            print(f"    N pairs: {len(mod_data)}")
    
    return df_var






#### Plot results of the wilcoxon test as a graph
def plot_networkx_graph_bidirectional(results_dict_greater : dict, 
                                      results_dict_less : dict, 
                                       data_type: str = "Syn", 
                                       min_p_bonf: float = 0.05, 
                                       min_sig_tests : int =0,
                                       all_network_nodes : list = None, 
                                       show_only : str ="both"):
    """
    Visualize network connections with directional significance.
    Red edges = significant decrease (greater test)
    Blue edges = significant increase (less test)
    
    Parameters
    ----------
    results_dict_greater : dict
        Results from wilcoxon test with alternative='greater'
    results_dict_less : dict
        Results from wilcoxon test with alternative='less'
    data_type : str
        'Syn' or 'Red'
    min_p_bonf : float
        Significance threshold
    min_sig_tests : int
        Minimum number of significant tests to show edge 
    all_network_nodes : list
        NECESSARY FOR THE FIXED LAYOUT
        If None -> only nodes with significant edges.
    show_only : str
        'both', 'red' (greater), or 'blue' (less), to plot only the edges corresponding to a specific test.
    """
    
    df_greater = results_dict_greater[data_type]
    df_less = results_dict_less[data_type]
    
    grouped_greater = df_greater.groupby("network")["p_val_bonf"].agg(lambda x: (x < min_p_bonf).sum())
    grouped_less = df_less.groupby("network")["p_val_bonf"].agg(lambda x: (x < min_p_bonf).sum())
    
    # Build graph
    G = nx.Graph()
    edge_colors = []
    edge_weights = []
    labels_dict = {}
    
    # Combine all network pairs
    all_networks = set(grouped_greater.index) | set(grouped_less.index)
    
    max_count = max(max(grouped_greater.values, default=0), max(grouped_less.values, default=0))
    
    for net in all_networks:
        n_sig_greater = grouped_greater.get(net, 0)
        n_sig_less = grouped_less.get(net, 0)
        
        if n_sig_greater > min_sig_tests or n_sig_less > min_sig_tests:
            net_tuple = tuple(net.split("-"))
            weight = 0  # Initialize weight
            
            # Determine edge color and weight based on which test is more significant
            if n_sig_greater > n_sig_less:
                if show_only in ["both", "red"]:  
                    edge_colors.append('#d62728')  
                    weight = (n_sig_greater / max_count) * 5 # Modify to change the thickness
                    labels_dict[(net_tuple[0], net_tuple[1])] = f"{n_sig_greater}"
                    edge_weights.append(weight)
                    G.add_edge(net_tuple[0], net_tuple[1], weight=weight)
            elif n_sig_less > n_sig_greater:
                if show_only in ["both", "blue"]:  
                    edge_colors.append('#1f77b4')  
                    weight = (n_sig_less / max_count) * 5
                    labels_dict[(net_tuple[0], net_tuple[1])] = f"{n_sig_less}"
                    edge_weights.append(weight)
                    G.add_edge(net_tuple[0], net_tuple[1], weight=weight)
    
    if len(G.nodes()) == 0:
        print(f"No networks to display.")
        return

    # FIXING THE LAYOUT HERE:
    # Add all the provided nodes
    if all_network_nodes:
        for node in all_network_nodes:
            if node not in G.nodes():
                G.add_node(node)
    
    # Define fixed circular layout based on all_network_nodes if provided
    if all_network_nodes:
        # Create circular positions for all networks in fixed order
        n_nodes = len(all_network_nodes)
        angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
        pos = {node: (np.cos(angle), np.sin(angle)) for node, angle in zip(all_network_nodes, angles)}
        # Ensure we only use nodes present in the graph
        pos = {node: pos[node] for node in G.nodes() if node in pos}
    else:
        # Fallback to circular layout computed from graph
        pos = nx.circular_layout(G)
    
    plt.figure(figsize=(10, 10))
    
    nx.draw(
        G, pos, with_labels=True, node_size=2000,
        edge_color=edge_colors, node_color="lightgray", width=edge_weights, font_size=18
    )
    
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels_dict,
                                 font_size=16, font_color='black')
    
    # Add legend
    legend_elements = [
        Patch(facecolor='#d62728', label='decrease'),
        Patch(facecolor='#1f77b4', label='increase'),
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=16)
    
    title = f"{data_type} - Edge Significance\n(threshold = {min_sig_tests+1} significant tests)"
    plt.title(title, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()




#################################################################### 
# Plots on the evolutions of metrics over time
####################################################################


def plot_pair_metric_over_sessions(df, metric, show_average=False, show_median=False, show_variance=True):
    """
    df: dataframe containing 'Subject', 'Session', 'Metric', 'Value'.
    metric: 'Syn' or 'Red'
    show_average: plot average across subjects
    show_median: plot median across subjects
    show_variance: show shaded variance bands around the average
    """

    dfm = df[df["Metric"] == metric]
    # Sort sessions numerically (convert to int for sorting, keep as string for display)
    session_order = sorted(dfm["Session"].unique(), key=lambda x: int(x))
    
    # Create a mapping from session to x-position
    session_to_x = {sess: i for i, sess in enumerate(session_order)}

    plt.figure(figsize=(12, 6))
    subjects = dfm["Subject"].unique()
    n_subj = len(subjects)

    colors = sns.color_palette("tab20", n_subj)
    color_map = dict(zip(subjects, colors))

    # Plot each subject
    for subj in subjects:
        dsub = dfm[dfm["Subject"] == subj].sort_values("Session", key=lambda x: x.astype(int))
        # Map sessions to x positions
        x_positions = [session_to_x[s] for s in dsub["Session"]]
        plt.plot(
            x_positions, dsub["Value"],
            marker="o", linewidth=1.8,
            color=color_map[subj],
            alpha=0.9,
            label=subj
        )
    
    # Plot variance bands (if average is shown)
    if show_average or show_variance:
        # Compute standard error per session
        df_se = dfm.groupby("Session").apply(lambda x: x["Value"].std() / np.sqrt(len(x))).reset_index()
        df_se.columns = ["Session", "Value"]
        df_se = df_se.sort_values("Session", key=lambda x: x.astype(int))
        
        # Compute mean per session
        df_avg = dfm.groupby("Session")["Value"].mean().reset_index()
        df_avg = df_avg.sort_values("Session", key=lambda x: x.astype(int))
        
        x_positions = [session_to_x[s] for s in df_avg["Session"]]
        
        # Plot variance band (mean ± SE)
        upper = df_avg["Value"] + df_se["Value"]
        lower = df_avg["Value"] - df_se["Value"]
        
        plt.fill_between(
            x_positions, lower, upper,
            alpha=0.1, color="black",
            label="±1 SE"
        )
        
        # Plot average line on top
        plt.plot(
            x_positions, df_avg["Value"],
            marker="o", linewidth=3,
            color="black",
            alpha=0.8,
            label="Mean",
            linestyle="--"
        )

    if show_median:
        df_median = dfm.groupby("Session")["Value"].median().reset_index()
        df_median = df_median.sort_values("Session", key=lambda x: x.astype(int))
        x_positions = [session_to_x[s] for s in df_median["Session"]]
        plt.plot(
            x_positions, df_median["Value"],
            marker="o", linewidth=3,
            color="mediumblue",
            alpha=0.8,
            label="Median",
            linestyle="--"
        )

    # Style - use numerically sorted session order
    plt.xticks(range(len(session_order)), session_order, rotation=45)
    plt.xlabel("Session")
    plt.ylabel(metric)
    pairname = dfm["Network_Pair"].iloc[0]
    plt.title(f"{metric} — {pairname}")
    plt.grid(alpha=0.3)

    # Unique legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    plt.legend(unique.values(), unique.keys(), bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.show()


def network_pair_across_sessions(oinfo_projected, yeoROIs, yeo_net, netA, netB, metric, show_average, show_median):

    df = build_pair_database_from_projected(oinfo_projected, yeoROIs, yeo_net, netA=netA, netB=netB)

    # Create a numeric session column BEFORE removing the V
    df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
    # Sort the dataframe by session number 
    df_sorted = df.sort_values(['Session_num', 'Subject']).reset_index(drop=True)
    # Now remove the V prefix - this will preserve the order
    df_sorted['Session'] = df_sorted['Session_num'].astype(str)
    df_sorted['Subject'] = df_sorted['Subject'].str.replace('GNV', '')
    # Remove the temporary Session_num column
    df_sorted = df_sorted.drop(columns=['Session_num'])
    # Print the session numbers in their order of appearance
    print("Session order:", df_sorted['Session'].unique())

    plot_pair_metric_over_sessions(df_sorted, metric=metric, show_average=show_average, show_median=show_median)



def build_pair_database_from_projected(
        oinfo_projected,
        yeoROIs,
        yeo_net,
        netA,
        netB,
        metrics=("Syn", "Red")
    ):
    """
    Builds a long-format DataFrame containing:
    Subject, Session, Metric, Network_Pair, Value

    Value is the average projected Oinfo for all ROI pairs
    (i in netA, j in netB).
    """

    # Get ROI indices for the two networks
    rois_A = [i for i, v in enumerate(yeoROIs) if v == yeo_net[netA]]
    rois_B = [i for i, v in enumerate(yeoROIs) if v == yeo_net[netB]]
    print(f"Network {netA} ROIs: {len(rois_A)} {rois_A}")
    print(f"Network {netB} ROIs: {len(rois_B)} {rois_B}")

    records = []

    for subject in oinfo_projected:
        for session in oinfo_projected[subject]:
            for metric in metrics:

                # 200×200 projected matrix
                mat = oinfo_projected[subject][session][metric]
                # Sanity check: see the indices of the block
                
                # print(f"Subject {subject}, Session {session}, Metric {metric}:")

                # Select ROI pairs (A,B)
                block = mat[np.ix_(rois_A, rois_B)]

                avg_val = np.nanmean(block)
                med_val = np.nanmedian(block)

                records.append({
                    "Subject": subject,
                    "Session": session,
                    "Metric": metric,
                    "Network_A": netA,
                    "Network_B": netB,
                    "Network_Pair": f"{netA}-{netB}",
                    "Value": avg_val,
                    "Median_Value": med_val
                })
    print(f"Network pair {netA}-{netB} ROIs: {len(records)}")
    print(f"ROI pairs in block: {len(rois_A)} × {len(rois_B)} = {len(rois_A)*len(rois_B)}")


    return pd.DataFrame(records)





def plot_multiple_edges_temporal_evolution(
    oinfo_projected, 
    yeoROIs, 
    yeo_net, 
    edge_pairs,
    metric='Syn',
    use_median=False,
    n_std_errors=3,
    figsize=(14, 8),
    show_mean_line=False,
    trend = None
):
    """
    Plot temporal evolution of multiple network edge pairs.
    Computes mean/median of subject-level means, with SE/IQR across subjects.
    
    Parameters:
    -----------
    oinfo_projected : dict
        Dictionary with structure: {subject: {session: {metric: matrix}}}
    yeoROIs : array
        Array mapping each ROI to its network ID
    yeo_net : dict
        Dictionary mapping network names to network IDs
    edge_pairs : list of tuples
        List of (netA, netB) tuples, e.g., [('DMN', 'FP'), ('DA', 'VA')]
    metric : str
        'Syn' or 'Red'
    use_median : bool
        If True, use median of means ± IQR of subject means; 
        if False, use mean of means ± n*SE of subject means
    n_std_errors : int
        Number of standard errors for the band (default: 3)
    figsize : tuple
        Figure size
    show_mean_line : bool
        If True, plot a black line showing the mean across all edge pairs with SE/IQR bands
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    # Collect data for all edge pairs
    all_data = []
    all_edge_means = []  # Store mean values per edge pair per session
    
    for netA, netB in edge_pairs:
        df = build_pair_database_from_projected(
            oinfo_projected, yeoROIs, yeo_net, 
            netA=netA, netB=netB, metrics=[metric]
        )
        
        # Filter for the specific metric
        df = df[df["Metric"] == metric].copy()
        
        # Create numeric session column
        df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
        df = df.sort_values('Session_num')
        df['Session_str'] = df['Session_num'].astype(str)
        df['Edge_Pair'] = f"{netA}-{netB}"
        
        all_data.append(df)
    
    # Combine all dataframes
    df_all = pd.concat(all_data, ignore_index=True)
    
    # Get sorted session order
    session_order = sorted(df_all['Session_str'].unique(), key=lambda x: int(x))
    session_to_x = {sess: i for i, sess in enumerate(session_order)}
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color palette for edge pairs
    colors = sns.color_palette("husl", len(edge_pairs))
    color_map = {f"{netA}-{netB}": colors[i] for i, (netA, netB) in enumerate(edge_pairs)}
    
    # Store means per session for overall line
    session_means_dict = {s: [] for s in session_order}
    
    # Plot each edge pair
    for edge_pair in df_all['Edge_Pair'].unique():
        df_edge = df_all[df_all['Edge_Pair'] == edge_pair]
        color = color_map[edge_pair]
        
        # Step 1: Compute subject-level means per session
        subject_means = df_edge.groupby(['Session_str', 'Subject'])['Value'].mean().reset_index()
        subject_means['Session_num'] = subject_means['Session_str'].astype(int)
        
        if use_median:
            # Step 2a: Compute median of subject means with IQR
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('median', 'median'),
                ('q25', lambda x: np.percentile(x, 25)),
                ('q75', lambda x: np.percentile(x, 75))
            ]).reset_index()
            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')
            
            x_positions = [session_to_x[s] for s in stats['Session_str']]
            
            # Store for overall line
            for sess, val in zip(stats['Session_str'], stats['median']):
                session_means_dict[sess].append(val)
            
            # Plot IQR band
            ax.fill_between(
                x_positions, stats['q25'], stats['q75'],
                alpha=0.15, color=color,
                label=f"{edge_pair} (IQR)"
            )
            
            # Plot median line
            ax.plot(
                x_positions, stats['median'],
                marker='o', linewidth=2.5,
                color=color, alpha=0.9
            )
            
        else:
            # Step 2b: Compute mean of subject means with SE
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('mean', 'mean'),
                ('se', lambda x: np.std(x) / np.sqrt(len(x)))
            ]).reset_index()
            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')
            
            x_positions = [session_to_x[s] for s in stats['Session_str']]
            
            # Store for overall line
            for sess, val in zip(stats['Session_str'], stats['mean']):
                session_means_dict[sess].append(val)
            
            # Compute SE band
            upper = stats['mean'] + n_std_errors * stats['se']
            lower = stats['mean'] - n_std_errors * stats['se']
            
            # Plot SE band
            ax.fill_between(
                x_positions, lower, upper,
                alpha=0.1, color=color,
                label=f"{edge_pair} (±{n_std_errors}SE)"
            )
            
            # Plot mean line
            ax.plot(
                x_positions, stats['mean'],
                marker='o', linewidth=2.5,
                color=color, alpha=0.9
            )
    
    # Plot overall mean line across all edge pairs WITH uncertainty band
    if show_mean_line:
        overall_means = []
        overall_ses = []
        overall_q25s = []
        overall_q75s = []
        
        for s in session_order:
            edge_values = session_means_dict[s]
            overall_means.append(np.mean(edge_values))
            
            if use_median:
                # IQR of edge pair means
                q25 = np.percentile(edge_values, 25)
                q75 = np.percentile(edge_values, 75)
                overall_q25s.append(q25)
                overall_q75s.append(q75)
            else:
                # SE of edge pair means
                se = np.std(edge_values) / np.sqrt(len(edge_values))
                overall_ses.append(se)
        
        x_positions_all = [session_to_x[s] for s in session_order]
        
        # Fill uncertainty band for black line
        if use_median:
            ax.fill_between(
                x_positions_all, 
                overall_q25s, 
                overall_q75s,
                alpha=0.2, 
                color='black',
                label='Mean (IQR)'
            )
        else:
            upper = np.array(overall_means) + np.array(overall_ses)
            lower = np.array(overall_means) - np.array(overall_ses)
            ax.fill_between(
                x_positions_all, 
                lower, 
                upper,
                alpha=0.1, 
                color='black',
                label=f'Mean (±SE)'
            )
        
        # Plot black line on top
        ax.plot(
            x_positions_all, overall_means,
            marker='D', linewidth=3.5, markersize=8,
            color='black', alpha=0.8,
            label='Mean',
            zorder=100  # Plot on top
        )
    
    # Styling
    ax.set_xticks(range(len(session_order)))
    ax.set_xticklabels(session_order, rotation=45, fontsize=15)
    ax.set_xlabel("Session", fontsize=1)
    
    ax.set_yticks(ax.get_yticks().round(3))
    ax.set_yticklabels(ax.get_yticks().round(3), fontsize=15)
    ax.set_ylabel(f"{metric} O-information", fontsize=18)
    
    ax.set_title(f"Temporal Evolution of Network Pairs, {metric}, {trend}", fontsize=20, weight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    # Remove duplicate labels
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(), 
        by_label.keys(), 
        bbox_to_anchor=(1.05, 1), 
        loc='upper left',
        fontsize=14
    )
    
    plt.tight_layout()
    
    return fig, ax


def plot_matrix_by_network_highlight(
        matrix,
        region_to_network,
        network_list,
        yeoOrder,
        highlight_pair=None,
        title="",
        cmap='viridis',
        figsize=(8,6),
        vmin=None,
        vmax=None
    ):
    """
    Plot a matrix reordered by network, with optional highlight of a (netA, netB) block.
    """

    matrix = np.asarray(matrix)
    N = matrix.shape[0]
    if matrix.shape[1] != N:
        raise ValueError("Matrix must be square")

    if len(region_to_network) != N:
        raise ValueError("region_to_network must have length N")

    region_to_network = np.asarray(region_to_network)

    # --- REORDER MATRIX ---
    mat_sorted = matrix[yeoOrder][:, yeoOrder]
    net_sorted = region_to_network[yeoOrder]
    # mat_sorted = matrix
    # net_sorted = region_to_network

    # --- PLOT ---
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat_sorted, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=14)

    # --- FIND NETWORK BOUNDARIES ---
    boundaries = []
    current = net_sorted[0]
    for i, n in enumerate(net_sorted):
        if n != current:
            boundaries.append(i)
            current = n

    # Draw dividing lines
    for b in boundaries:
        ax.axhline(b - 0.5, color="black", lw=0.6)
        ax.axvline(b - 0.5, color="black", lw=0.6)

    # Set tick positions
    tick_positions = []
    start = 0
    for b in boundaries + [len(net_sorted)]:
        tick_positions.append((start + b - 1) / 2)
        start = b

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(network_list, rotation=90, fontsize=11)
    ax.set_yticklabels(network_list, fontsize=11)

    # --- OPTIONAL: HIGHLIGHT A SPECIFIC NETWORK PAIR ---
    if highlight_pair is not None:
        netA, netB = highlight_pair

        # ROI indices in sorted space
        idxA = np.where(net_sorted == netA)[0]
        idxB = np.where(net_sorted == netB)[0]

        if len(idxA) > 0 and len(idxB) > 0:
            x0 = idxB.min() - 0.5
            y0 = idxA.min() - 0.5
            w = idxB.max() - idxB.min() + 1
            h = idxA.max() - idxA.min() + 1

            ax.add_patch(
                patches.Rectangle(
                    (x0, y0), w, h,
                    fill=False,
                    edgecolor="red",
                    lw=2
                )
            )

    plt.tight_layout()
    plt.show()

    return {
        "matrix_sorted": mat_sorted,
        "order": yeoOrder,
        "net_sorted": net_sorted,
        "boundaries": boundaries
    }







def plot_pair_metric_over_sessions(df, metric, show_average=False, show_median=False, show_variance=True):
    """
    df: dataframe containing 'Subject', 'Session', 'Metric', 'Value'.
    metric: 'Syn' or 'Red'
    show_average: plot average across subjects
    show_median: plot median across subjects
    show_variance: show shaded variance bands around the average
    """

    dfm = df[df["Metric"] == metric]
    # Sort sessions numerically (convert to int for sorting, keep as string for display)
    session_order = sorted(dfm["Session"].unique(), key=lambda x: int(x))
    
    # Create a mapping from session to x-position
    session_to_x = {sess: i for i, sess in enumerate(session_order)}

    plt.figure(figsize=(12, 6))
    subjects = dfm["Subject"].unique()
    n_subj = len(subjects)

    colors = sns.color_palette("tab20", n_subj)
    color_map = dict(zip(subjects, colors))

    # Plot each subject
    for subj in subjects:
        dsub = dfm[dfm["Subject"] == subj].sort_values("Session", key=lambda x: x.astype(int))
        # Map sessions to x positions
        x_positions = [session_to_x[s] for s in dsub["Session"]]
        plt.plot(
            x_positions, dsub["Value"],
            marker="o", linewidth=1.8,
            color=color_map[subj],
            alpha=0.9,
            label=subj
        )
    
    # Plot variance bands (if average is shown)
    if show_average or show_variance:
        # Compute standard error per session
        df_se = dfm.groupby("Session").apply(lambda x: x["Value"].std() / np.sqrt(len(x))).reset_index()
        df_se.columns = ["Session", "Value"]
        df_se = df_se.sort_values("Session", key=lambda x: x.astype(int))
        
        # Compute mean per session
        df_avg = dfm.groupby("Session")["Value"].mean().reset_index()
        df_avg = df_avg.sort_values("Session", key=lambda x: x.astype(int))
        
        x_positions = [session_to_x[s] for s in df_avg["Session"]]
        
        # Plot variance band (mean ± SE)
        upper = df_avg["Value"] + df_se["Value"]
        lower = df_avg["Value"] - df_se["Value"]
        
        plt.fill_between(
            x_positions, lower, upper,
            alpha=0.1, color="black",
            label="±1 SE"
        )
        
        # Plot average line on top
        plt.plot(
            x_positions, df_avg["Value"],
            marker="o", linewidth=3,
            color="black",
            alpha=0.8,
            label="Mean",
            linestyle="--"
        )

    if show_median:
        df_median = dfm.groupby("Session")["Value"].median().reset_index()
        df_median = df_median.sort_values("Session", key=lambda x: x.astype(int))
        x_positions = [session_to_x[s] for s in df_median["Session"]]
        plt.plot(
            x_positions, df_median["Value"],
            marker="o", linewidth=3,
            color="mediumblue",
            alpha=0.8,
            label="Median",
            linestyle="--"
        )

    # Style - use numerically sorted session order
    plt.xticks(range(len(session_order)), session_order, rotation=45)
    plt.xlabel("Session")
    plt.ylabel(metric)
    pairname = dfm["Network_Pair"].iloc[0]
    plt.title(f"{metric} — {pairname}")
    plt.grid(alpha=0.3)

    # Unique legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    plt.legend(unique.values(), unique.keys(), bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.show()


def network_pair_across_sessions(oinfo_projected, yeoROIs, yeo_net, netA, netB, metric, show_average, show_median):
    
    df = build_pair_database_from_projected(oinfo_projected, yeoROIs, yeo_net, netA=netA, netB=netB)

    # Create a numeric session column BEFORE removing the V
    df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
    # Sort the dataframe by session number 
    df_sorted = df.sort_values(['Session_num', 'Subject']).reset_index(drop=True)
    # Now remove the V prefix - this will preserve the order
    df_sorted['Session'] = df_sorted['Session_num'].astype(str)
    df_sorted['Subject'] = df_sorted['Subject'].str.replace('GNV', '')
    # Remove the temporary Session_num column
    df_sorted = df_sorted.drop(columns=['Session_num'])
    # Print the session numbers in their order of appearance
    print("Session order:", df_sorted['Session'].unique())

    plot_pair_metric_over_sessions(df_sorted, metric=metric, show_average=show_average, show_median=show_median)







def plot_multiple_edges_temporal_evolution(
    oinfo_projected, 
    yeoROIs, 
    yeo_net, 
    edge_pairs,
    metric='Syn',
    use_median=False,
    n_std_errors=3,
    figsize=(14, 8),
    show_mean_line=False,
    trend = None
):
    """
    Plot temporal evolution of multiple network edge pairs.
    Computes mean/median of subject-level means, with SE/IQR across subjects.
    
    Parameters:
    -----------
    oinfo_projected : dict
        Dictionary with structure: {subject: {session: {metric: matrix}}}
    yeoROIs : array
        Array mapping each ROI to its network ID
    yeo_net : dict
        Dictionary mapping network names to network IDs
    edge_pairs : list of tuples
        List of (netA, netB) tuples, e.g., [('DMN', 'FP'), ('DA', 'VA')]
    metric : str
        'Syn' or 'Red'
    use_median : bool
        If True, use median of means ± IQR of subject means; 
        if False, use mean of means ± n*SE of subject means
    n_std_errors : int
        Number of standard errors for the band (default: 3)
    figsize : tuple
        Figure size
    show_mean_line : bool
        If True, plot a black line showing the mean across all edge pairs with SE/IQR bands
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    # Collect data for all edge pairs
    all_data = []
    all_edge_means = []  # Store mean values per edge pair per session
    
    for netA, netB in edge_pairs:
        df = build_pair_database_from_projected(
            oinfo_projected, yeoROIs, yeo_net, 
            netA=netA, netB=netB, metrics=[metric]
        )
        
        # Filter for the specific metric
        df = df[df["Metric"] == metric].copy()
        
        # Create numeric session column
        df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
        df = df.sort_values('Session_num')
        df['Session_str'] = df['Session_num'].astype(str)
        df['Edge_Pair'] = f"{netA}-{netB}"
        
        all_data.append(df)
    
    # Combine all dataframes
    df_all = pd.concat(all_data, ignore_index=True)
    
    # Get sorted session order
    session_order = sorted(df_all['Session_str'].unique(), key=lambda x: int(x))
    session_to_x = {sess: i for i, sess in enumerate(session_order)}
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color palette for edge pairs
    colors = sns.color_palette("husl", len(edge_pairs))
    color_map = {f"{netA}-{netB}": colors[i] for i, (netA, netB) in enumerate(edge_pairs)}
    
    # Store means per session for overall line
    session_means_dict = {s: [] for s in session_order}
    
    # Plot each edge pair
    for edge_pair in df_all['Edge_Pair'].unique():
        df_edge = df_all[df_all['Edge_Pair'] == edge_pair]
        color = color_map[edge_pair]
        
        # Step 1: Compute subject-level means per session
        subject_means = df_edge.groupby(['Session_str', 'Subject'])['Value'].mean().reset_index()
        subject_means['Session_num'] = subject_means['Session_str'].astype(int)
        
        if use_median:
            # Step 2a: Compute median of subject means with IQR
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('median', 'median'),
                ('q25', lambda x: np.percentile(x, 25)),
                ('q75', lambda x: np.percentile(x, 75))
            ]).reset_index()
            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')
            
            x_positions = [session_to_x[s] for s in stats['Session_str']]
            
            # Store for overall line
            for sess, val in zip(stats['Session_str'], stats['median']):
                session_means_dict[sess].append(val)
            
            # Plot IQR band
            ax.fill_between(
                x_positions, stats['q25'], stats['q75'],
                alpha=0.15, color=color,
                label=f"{edge_pair} (IQR)"
            )
            
            # Plot median line
            ax.plot(
                x_positions, stats['median'],
                marker='o', linewidth=2.5,
                color=color, alpha=0.9
            )
            
        else:
            # Step 2b: Compute mean of subject means with SE
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('mean', 'mean'),
                ('se', lambda x: np.std(x) / np.sqrt(len(x)))
            ]).reset_index()
            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')
            
            x_positions = [session_to_x[s] for s in stats['Session_str']]
            
            # Store for overall line
            for sess, val in zip(stats['Session_str'], stats['mean']):
                session_means_dict[sess].append(val)
            
            # Compute SE band
            upper = stats['mean'] + n_std_errors * stats['se']
            lower = stats['mean'] - n_std_errors * stats['se']
            
            # Plot SE band
            ax.fill_between(
                x_positions, lower, upper,
                alpha=0.1, color=color,
                label=f"{edge_pair} (±{n_std_errors}SE)"
            )
            
            # Plot mean line
            ax.plot(
                x_positions, stats['mean'],
                marker='o', linewidth=2.5,
                color=color, alpha=0.9
            )
    
    # Plot overall mean line across all edge pairs WITH uncertainty band
    if show_mean_line:
        overall_means = []
        overall_ses = []
        overall_q25s = []
        overall_q75s = []
        
        for s in session_order:
            edge_values = session_means_dict[s]
            overall_means.append(np.mean(edge_values))
            
            if use_median:
                # IQR of edge pair means
                q25 = np.percentile(edge_values, 25)
                q75 = np.percentile(edge_values, 75)
                overall_q25s.append(q25)
                overall_q75s.append(q75)
            else:
                # SE of edge pair means
                se = np.std(edge_values) / np.sqrt(len(edge_values))
                overall_ses.append(se)
        
        x_positions_all = [session_to_x[s] for s in session_order]
        
        # Fill uncertainty band for black line
        if use_median:
            ax.fill_between(
                x_positions_all, 
                overall_q25s, 
                overall_q75s,
                alpha=0.2, 
                color='black',
                label='Mean (IQR)'
            )
        else:
            upper = np.array(overall_means) + np.array(overall_ses)
            lower = np.array(overall_means) - np.array(overall_ses)
            ax.fill_between(
                x_positions_all, 
                lower, 
                upper,
                alpha=0.1, 
                color='black',
                label=f'Mean (±SE)'
            )
        
        # Plot black line on top
        ax.plot(
            x_positions_all, overall_means,
            marker='D', linewidth=3.5, markersize=8,
            color='black', alpha=0.8,
            label='Mean',
            zorder=100  # Plot on top
        )
    
    # Styling
    ax.set_xticks(range(len(session_order)))
    ax.set_xticklabels(session_order, rotation=45, fontsize=15)
    ax.set_xlabel("Session", fontsize=1)
    
    ax.set_yticks(ax.get_yticks().round(3))
    ax.set_yticklabels(ax.get_yticks().round(3), fontsize=15)
    ax.set_ylabel(f"{metric} O-information", fontsize=18)
    
    ax.set_title(f"Temporal Evolution of Network Pairs, {metric}, {trend}", fontsize=20, weight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    # Remove duplicate labels
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(), 
        by_label.keys(), 
        bbox_to_anchor=(1.05, 1), 
        loc='upper left',
        fontsize=14
    )
    
    plt.tight_layout()
    
    return fig, ax


def plot_multiple_triplets_temporal_evolution(
    oinfo_projected, 
    yeoROIs, 
    yeo_net, 
    network_triplets,
    metric='Syn',
    use_median=False,
    n_std_errors=3,
    figsize=(14, 8),
    show_mean_line=False,
    trend=None
):
    """
    Plot temporal evolution for network triplets (3 networks).
    Same logic as pair version but extended to triplets.
    """

    all_data = []
    session_means_dict = {}

    # ---- BUILD DATA ----
    for netA, netB, netC in network_triplets:
        df = build_network_database(
            oinfo_projected, yeoROIs, yeo_net,
            [netA, netB, netC],
            metrics=[metric]
        )

        df = df[df["Metric"] == metric].copy()

        df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
        df = df.sort_values('Session_num')
        df['Session_str'] = df['Session_num'].astype(str)

        df['Triplet'] = f"{netA}-{netB}-{netC}"
        all_data.append(df)

    df_all = pd.concat(all_data, ignore_index=True)

    session_order = sorted(df_all['Session_str'].unique(), key=lambda x: int(x))
    session_to_x = {sess: i for i, sess in enumerate(session_order)}

    session_means_dict = {s: [] for s in session_order}

    fig, ax = plt.subplots(figsize=figsize)

    colors = sns.color_palette("husl", len(network_triplets))
    color_map = {
        f"{a}-{b}-{c}": colors[i]
        for i, (a, b, c) in enumerate(network_triplets)
    }

    # ---- PLOT EACH TRIPLET ----
    for triplet in df_all['Triplet'].unique():
        df_trip = df_all[df_all['Triplet'] == triplet]
        color = color_map[triplet]

        subject_means = df_trip.groupby(
            ['Session_str', 'Subject']
        )['Value'].mean().reset_index()

        if use_median:
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('median', 'median'),
                ('q25', lambda x: np.percentile(x, 25)),
                ('q75', lambda x: np.percentile(x, 75))
            ]).reset_index()

            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')

            x = [session_to_x[s] for s in stats['Session_str']]

            for s, v in zip(stats['Session_str'], stats['median']):
                session_means_dict[s].append(v)

            ax.fill_between(x, stats['q25'], stats['q75'],
                            alpha=0.15, color=color,
                            label=f"{triplet} (IQR)")

            ax.plot(x, stats['median'],
                    marker='o', linewidth=2.5,
                    color=color)

        else:
            stats = subject_means.groupby('Session_str')['Value'].agg([
                ('mean', 'mean'),
                ('se', lambda x: np.std(x) / np.sqrt(len(x)))
            ]).reset_index()

            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')

            x = [session_to_x[s] for s in stats['Session_str']]

            for s, v in zip(stats['Session_str'], stats['mean']):
                session_means_dict[s].append(v)

            upper = stats['mean'] + n_std_errors * stats['se']
            lower = stats['mean'] - n_std_errors * stats['se']

            ax.fill_between(x, lower, upper,
                            alpha=0.1, color=color,
                            label=f"{triplet} (±{n_std_errors}SE)")

            ax.plot(x, stats['mean'],
                    marker='o', linewidth=2.5,
                    color=color)

    # ---- OVERALL LINE ----
    if show_mean_line:
        overall_means = []
        overall_ses = []
        overall_q25s = []
        overall_q75s = []

        for s in session_order:
            vals = session_means_dict[s]
            overall_means.append(np.mean(vals))

            if use_median:
                overall_q25s.append(np.percentile(vals, 25))
                overall_q75s.append(np.percentile(vals, 75))
            else:
                overall_ses.append(np.std(vals) / np.sqrt(len(vals)))

        x_all = [session_to_x[s] for s in session_order]

        if use_median:
            ax.fill_between(x_all, overall_q25s, overall_q75s,
                            color='black', alpha=0.2,
                            label='Mean (IQR)')
        else:
            upper = np.array(overall_means) + np.array(overall_ses)
            lower = np.array(overall_means) - np.array(overall_ses)

            ax.fill_between(x_all, lower, upper,
                            color='black', alpha=0.1,
                            label='Mean (±SE)')

        ax.plot(x_all, overall_means,
                color='black', linewidth=3.5,
                marker='D', markersize=8,
                label='Mean', zorder=100)

    # ---- STYLE ----
    ax.set_xticks(range(len(session_order)))
    ax.set_xticklabels(session_order, rotation=45, fontsize=15)
    ax.set_ylabel(f"{metric} O-information", fontsize=18)
    ax.set_title(f"Temporal Evolution of Network Triplets ({trend})",
                 fontsize=20, weight='bold')

    ax.grid(alpha=0.3, linestyle='--')

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    ax.legend(by_label.values(), by_label.keys(),
              bbox_to_anchor=(1.05, 1),
              loc='upper left', fontsize=14)

    plt.tight_layout()

    return fig, ax



def plot_matrix_by_network_simple(matrix, region_to_network, network_list, yeoOrder, title="", cmap='viridis', show_colorbar=True, figsize=(8,6), vmin=None, vmax=None):
    """
    Plots an NxN matrix reordered by network, with rectangular blocks
    highlighting the boundaries between networks.

    Parameters
    ----------
    matrix : np.ndarray (NxN)
        Matrix to plot.
    region_to_network : list or array
        Assignment of each region to a network.
        Must have length N.
    network_list : list
        List of network names in the desired order.
    title : str
        Plot title.
    cmap : str
        Colormap to use.
    vmin : float or None
        Minimum value of the colorbar.
    vmax : float or None
        Maximum value of the colorbar.
    """
    matrix = np.asarray(matrix)
    N = matrix.shape[0]
    if matrix.shape[1] != N:
        raise ValueError("The matrix must be square (NxN).")

    if len(region_to_network) != N:
        raise ValueError("region_to_network must have length N.")

    region_to_network = np.array(region_to_network)

    # --- REORDERING ---
    matrix_sorted = matrix[yeoOrder][:, yeoOrder]
    region_to_network_sorted = region_to_network[yeoOrder]

    # --- Plot ---
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix_sorted, cmap=cmap, vmin=vmin, vmax=vmax)
    if show_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=14)

    # --- Compute network boundaries ---
    boundaries = []
    current_label = region_to_network_sorted[0]
    for i, lbl in enumerate(region_to_network_sorted):
        if lbl != current_label:
            boundaries.append(i)
            current_label = lbl

    # Draw boundary lines
    for b in boundaries:
        ax.axhline(b - 0.5, color="black", lw=0.6)
        ax.axvline(b - 0.5, color="black", lw=0.6)

    # --- Tick positions and labels ---
    tick_positions = []
    start = 0
    for b in list(boundaries) + [len(region_to_network_sorted)]:
        tick_positions.append((start + b - 1) / 2)
        start = b

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(network_list, rotation=90, fontsize=12)
    ax.set_yticklabels(network_list, fontsize=12)

    # --- Draw rectangles around within-network blocks ---
    start_idx = 0
    for end_idx in boundaries + [len(region_to_network_sorted)]:
        size = end_idx - start_idx
        rect = patches.Rectangle(
            (start_idx - 0.5, start_idx - 0.5),
            size, size,
            fill=False,
            edgecolor='black',
            lw=1.5
        )
        ax.add_patch(rect)
        start_idx = end_idx

    plt.tight_layout()
    plt.show()

    return {
        "matrix_sorted": matrix_sorted,
        "order": yeoOrder,
        "boundaries": boundaries
    }

def plot_multiple_triplets_temporal_evolution_subj(
    oinfo_projected,
    yeoROIs,
    yeo_net,
    network_triplets,
    metric='Syn',
    use_median=False,
    n_std_errors=3,
    figsize=None,
    show_mean_line=False,
    trend=None,
    subject=None  # None = all subjects, str = one subject, list = subset
):
    all_data = []

    for netA, netB, netC in network_triplets:
        df = build_network_database(
            oinfo_projected, yeoROIs, yeo_net,
            [netA, netB, netC],
            metrics=[metric]
        )

        df = df[df["Metric"] == metric].copy()
        df['Session_num'] = df['Session'].str.extract(r'(\d+)').astype(int)
        df = df.sort_values('Session_num')
        df['Session_str'] = df['Session_num'].astype(str)
        df['Triplet'] = f"{netA}-{netB}-{netC}"
        all_data.append(df)

    df_all = pd.concat(all_data, ignore_index=True)

    # subjects
    if subject is None:
        subjects = sorted(df_all['Subject'].unique())
    elif isinstance(subject, str):
        subjects = [subject]
    else:
        subjects = list(subject)

    missing = set(subjects) - set(df_all['Subject'].unique())
    if missing:
        raise ValueError(f"Subject(s) not found in data: {missing}")

    n_subjects = len(subjects)
    n_cols = min(3, n_subjects)
    n_rows = math.ceil(n_subjects / n_cols)

    if figsize is None:
        figsize = (6 * n_cols, 4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                             sharey=True, sharex=True)
    axes = np.array(axes).flatten() 

    session_order = sorted(df_all['Session_str'].unique(), key=lambda x: int(x))
    session_to_x = {sess: i for i, sess in enumerate(session_order)}

    colors = sns.color_palette("husl", len(network_triplets))
    color_map = {
        f"{a}-{b}-{c}": colors[i]
        for i, (a, b, c) in enumerate(network_triplets)
    }

    for ax, subj in zip(axes, subjects):
        df_subj = df_all[df_all['Subject'] == subj]
        session_means_dict = {s: [] for s in session_order}

        for triplet in df_subj['Triplet'].unique():
            df_trip = df_subj[df_subj['Triplet'] == triplet]
            color = color_map[triplet]

            subject_means = df_trip.groupby(
                ['Session_str', 'Subject']
            )['Value'].mean().reset_index()

            if use_median:
                stats = subject_means.groupby('Session_str')['Value'].agg([
                    ('median', 'median'),
                    ('q25', lambda x: np.percentile(x, 25)),
                    ('q75', lambda x: np.percentile(x, 75))
                ]).reset_index()
            else:
                stats = subject_means.groupby('Session_str')['Value'].agg([
                    ('mean', 'mean'),
                    ('se', lambda x: np.std(x) / np.sqrt(len(x)))
                ]).reset_index()

            stats['Session_num'] = stats['Session_str'].astype(int)
            stats = stats.sort_values('Session_num')
            x = [session_to_x[s] for s in stats['Session_str']]

            if use_median:
                for s, v in zip(stats['Session_str'], stats['median']):
                    session_means_dict[s].append(v)

                ax.fill_between(x, stats['q25'], stats['q75'],
                                alpha=0.15, color=color,
                                label=f"{triplet} (IQR)")
                ax.plot(x, stats['median'], marker='o', linewidth=2, color=color)

            else:
                for s, v in zip(stats['Session_str'], stats['mean']):
                    session_means_dict[s].append(v)

                upper = stats['mean'] + n_std_errors * stats['se']
                lower = stats['mean'] - n_std_errors * stats['se']

                ax.fill_between(x, lower, upper,
                                alpha=0.1, color=color,
                                label=f"{triplet} (±{n_std_errors}SE)")
                ax.plot(x, stats['mean'], marker='o', linewidth=2, color=color)

        if show_mean_line:
            overall_means, overall_ses, overall_q25s, overall_q75s = [], [], [], []

            for s in session_order:
                vals = session_means_dict[s]
                overall_means.append(np.mean(vals))
                if use_median:
                    overall_q25s.append(np.percentile(vals, 25))
                    overall_q75s.append(np.percentile(vals, 75))
                else:
                    overall_ses.append(np.std(vals) / np.sqrt(len(vals)))

            x_all = [session_to_x[s] for s in session_order]

            if use_median:
                ax.fill_between(x_all, overall_q25s, overall_q75s,
                                color='black', alpha=0.2, label='Mean (IQR)')
            else:
                upper = np.array(overall_means) + np.array(overall_ses)
                lower = np.array(overall_means) - np.array(overall_ses)
                ax.fill_between(x_all, lower, upper,
                                color='black', alpha=0.1, label='Mean (±SE)')

            ax.plot(x_all, overall_means, color='black', linewidth=3,
                    marker='D', markersize=7, label='Mean', zorder=100)

        ax.set_title(f"Subject {subj}", fontsize=13, weight='bold')
        ax.set_xticks(range(len(session_order)))
        ax.set_xticklabels(session_order, rotation=45, fontsize=10)
        ax.set_ylabel(f"{metric} O-information", fontsize=11)
        ax.grid(alpha=0.3, linestyle='--')

    for ax in axes[n_subjects:]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(),
               loc='upper right', bbox_to_anchor=(1.02, 1),
               fontsize=11, title='Triplet')

    fig.suptitle(
        f"Temporal Evolution of Network Triplets ({trend})",
        fontsize=16, weight='bold', y=1.02
    )

    plt.tight_layout()
    return fig, axes

################################################################################
# Heatmaps 
################################################################################

def heatmap(data, row_labels, col_labels, ax=None,
            cbar_kw=None, cbarlabel="", **kwargs):

    if ax is None:
        ax = plt.gca()

    if cbar_kw is None:
        cbar_kw = {}

    # Plot the heatmap
    im = ax.imshow(data, **kwargs)

    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.75, **cbar_kw)
    cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")

    # Show all ticks and label them with the respective list entries.
    ax.set_xticks(range(data.shape[1]), labels=col_labels,
                  rotation=-60, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(data.shape[0]), labels=row_labels)

    # Let the horizontal axes labeling appear on top.
    ax.tick_params(top=True, bottom=False,
                   labeltop=True, labelbottom=False)

    # Turn spines off and create white grid.
    ax.spines[:].set_visible(False)

    ax.set_xticks(np.arange(data.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar


def annotate_heatmap(im, data=None, valfmt="{x:.2f}",
                     textcolors=("black", "white"),
                     threshold=None, **textkw):

    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max())/2.

    kw = dict(horizontalalignment="center",
              verticalalignment="center")
    
    kw.update(textkw)

    if isinstance(valfmt, str):
        valfmt = matplotlib.ticker.StrMethodFormatter(valfmt)

    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j, i, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts


