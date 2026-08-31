import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import xgi
import statsmodels.formula.api as smf
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from itertools import combinations_with_replacement, combinations
from collections import Counter
from statsmodels.stats.multitest import multipletests
import sys


# Custom and plotting imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Add utils and related functions
main_folder='Katia_semester/Katia_Neurotin'
utils_dir = f'/media/RCPNAS/Data/{main_folder}/Code/HOI/utils'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

utils_Oinfo = '/media/RCPNAS/Data/{main_folder}/Code/WP2/utils_Oinfo'
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

from utils_Oinfo.utils_preprocessing import build_network_database
from utils_Oinfo.utils_linear_regression import get_ranked_res, get_ranked_res_robust


def compute_syn_proportion_dataframe(
    oinfo_dict,
    utils_all,
    n_parcels,
    gsr_label,
    syn_key="Syn",
):
    """
    Calcola la proporzione di synergy per soggetto/sessione.

    Returns
    -------
    df_syn : pandas.DataFrame
        Colonne:
            Subject, Session, GSR, ProportionSyn
    """

    rows = []

    size = n_parcels * n_parcels * n_parcels
    parcellation_key = f"r{n_parcels}"

    for subj, oinfo_subj in oinfo_dict.items():

        subj_id = subj[:3]

        if subj_id not in utils_all:
            print(f"{subj}: utils mancanti, skip.")
            continue

        Pcx = utils_all[subj_id]["inds_to_NaN_NF"][parcellation_key] - 1
        Pcx = np.asarray(Pcx, dtype=int)
        Pcx = Pcx[Pcx < n_parcels]

        nb_Pcx_nan = n_parcels**3 - (n_parcels - Pcx.shape[0])**3

        print(
            f"Subject: {subj} | "
            f"GSR: {gsr_label} | "
            f"nb Pcx nan: {nb_Pcx_nan}"
        )

        for sess, oinfo_sess in oinfo_subj.items():

            if syn_key not in oinfo_sess:
                print(f"{subj} {sess}: manca {syn_key}, skip.")
                continue

            data = np.asarray(oinfo_sess[syn_key])

            n_nan = np.count_nonzero(np.isnan(data))

            percentage_nan_corrected = (
                (n_nan - nb_Pcx_nan)
                / (size - nb_Pcx_nan)
            )

            proportion_syn = 1.0 - percentage_nan_corrected

            rows.append({
                "Subject": subj_id,
                "Session": sess,
                "GSR": gsr_label,
                "ProportionSyn": proportion_syn,
                "NNan": n_nan,
                "NPcxNan": nb_Pcx_nan,
            })

    return pd.DataFrame(rows)


import numpy as np


def compute_proportion_dict(
    oinfo_dict,
    utils_all,
    n_parcels,
    metrics=("Red", "Syn"),
):
    """
    Crea un dizionario con la stessa struttura di oinfo_dict,
    ma con la proporzione di valori validi per ogni metrica.

    Output:
        results[subj][sess]["Red"] = proportion_red
        results[subj][sess]["Syn"] = proportion_syn
    """

    results = {}

    size = n_parcels ** 3
    parcellation_key = f"r{n_parcels}"

    for subj, oinfo_subj in oinfo_dict.items():

        subj_id = subj[:3]

        if subj_id not in utils_all:
            print(f"{subj}: utils mancanti, skip.")
            continue

        Pcx = utils_all[subj_id]["inds_to_NaN_NF"][parcellation_key] - 1
        Pcx = np.asarray(Pcx, dtype=int)
        Pcx = Pcx[Pcx < n_parcels]

        nb_Pcx_nan = n_parcels**3 - (n_parcels - Pcx.shape[0])**3

        print(
            f"Subject: {subj} | "
            f"nb Pcx nan: {nb_Pcx_nan}"
        )

        results[subj] = {}

        for sess, oinfo_sess in oinfo_subj.items():

            results[subj][sess] = {}

            for metric in metrics:

                if metric not in oinfo_sess:
                    print(f"{subj} {sess}: manca {metric}, skip.")
                    results[subj][sess][metric] = np.nan
                    continue

                data = oinfo_sess[metric]

                n_nan = np.count_nonzero(np.isnan(data))

                percentage_nan_corrected = (
                    (n_nan - nb_Pcx_nan)
                    / (size - nb_Pcx_nan)
                )

                proportion = 1.0 - percentage_nan_corrected

                results[subj][sess][metric] = proportion

                print(
                    f"{subj} {sess} {metric} | "
                    f"n_nan={n_nan} | "
                    f"proportion={proportion:.4f}"
                )

    return results

#Example usage
# results_100_NF_proportions = compute_proportion_dict(
#     oinfo_dict=oinfo_NF_100,
#     utils_all=utils_all,
#     n_parcels=100,
#     metrics=("Red", "Syn"),
# )


################################################################################################
#  binary presence matrix -> 1 or NaN -> 0 (for red and syn)
################################################################################################

def presence_matrix(oinfo):
    '''
    Disregard value and keep only presence of red and syn 
    Parameters:
        oinfo (dict): oinfo 
    Returns:
        count (dict): matrix of region triplets, 1 if region is metric dominated for metric red and syn
    '''
    count = {}
    for subj in oinfo.keys():
        print(f'Computing subject {subj}')
        count[subj] = {}
        for session in oinfo[subj].keys():
            count[subj][session] = {}
            for metric in oinfo[subj][session].keys():
                data = oinfo[subj][session][metric].copy() ###IMPORTANT!!! adding copy 
                if metric == 'Syn':
                    data[data < 0] = 1 # disregards value, keep info that is a value and keep nans
                if metric == 'Red':
                    data[data > 0] = 1 
                count[subj][session][metric] = data
    return count

################################################################################################
#  Network counts of presence
################################################################################################

SUBJECT_IDS = ['002GNV', '003GNV', '004GNV', '005GNV', '008GNV', '012GNV', '013GNV', '016GNV', '020GNV', '021GNV', 
               '023GNV', '025GNV', '026GNV', '034GNV', '037GNV', '041GNV', '043GNV', '048GNV', '049GNV', '054GNV', '056GNV']

def count_network(oinfo,yeo_rois, yeo_net, subjects=SUBJECT_IDS, metrics=['Red', 'Syn']):
    '''
    Porportion of all triplets
    Parameters:
        oinfo (dict): oinfo 
        subjects (list): subjects to include
    Returns:
        results (dict): proportion of syn/red for all triplets networks overall and session-level
    '''

    results = {metric: {} for metric in metrics}

    nb_comb = 3
    for net_comb in sorted(combinations_with_replacement(yeo_net.keys(), nb_comb)):
        df = build_network_database(oinfo,yeo_rois, yeo_net, list(net_comb))
        df = df[df['Subject'].isin(subjects)]
        for metric in metrics:
            df_metric = df[df.Metric == metric].copy()
            df_metric = df_metric.dropna(subset=["Value", "Session", "Subject"])
            df_metric = df_metric.reset_index(drop=True) 
            print(df_metric.head())     

            key = "-".join(sorted(net_comb))
            results[metric][key] = (df_metric.groupby('Session')['Value'].mean().mean(),
                                    df_metric.groupby('Session')['Value'].mean())
        

    return results

################################################################################################
#  Plot top networks session-level
################################################################################################

def plot_heatmap_counts(data, m, title, n=None, figsize=(40,20), cmap='Reds'):
    '''
    Plot heatmap proportion, x axis Sesssion and y-axis top n largest triplets with 
    Parameters:
        data (dict): THI score deltas
        m (str): metric 'Syn' or 'Red'
        title (str): title of plot
        n (int): plot top n, if None plot all triplets
        figsize (tuple): size of plot
        cmap (str): plt color map
    '''
    rows = []

    for metric, triplets in data.items(): 
        for triplet, (_, values) in triplets.items():
            for session, val in values.items():
                rows.append({
                    "Metric": metric,
                    "Triplet": triplet,
                    "Session": session,
                    "Value": val
                })

    df = pd.DataFrame(rows)
    df = df[df["Metric"] == m]
    if n != None:
        top_triplets = (df.groupby("Triplet")["Value"].mean().nlargest(n).index)
        df = df[df["Triplet"].isin(top_triplets)]

    heatmap_df = df.pivot(index="Triplet", columns="Session", values="Value")

    heatmap_df = heatmap_df.reindex(sorted(heatmap_df.columns), axis=1)
    if n != None:
        heatmap_df = heatmap_df.loc[top_triplets] 

    # Plot
    plt.figure(figsize=figsize)
    sns.heatmap(heatmap_df, cmap=cmap, annot=True, fmt=".3f")

    plt.xlabel("Session")
    plt.ylabel("Triplet Networks")
    plt.title(title)

    plt.tight_layout()
    plt.show()


def global_corr_lmm_100_200(
    results_100,
    results_200,
    metrics=("Red", "Syn"),
):
    rows = []
    summary_rows = []

    for metric in metrics:

        common_keys = sorted(
            set(results_100[metric].keys())
            & set(results_200[metric].keys())
        )

        for network in common_keys:

            value_100 = results_100[metric][network]
            value_200 = results_200[metric][network]

            # struttura LMM: (model_result, mean_value, session_level)
            session_100 = value_100[2]
            session_200 = value_200[2]

            df_xy = pd.concat(
                [
                    session_100.rename("Value100"),
                    session_200.rename("Value200"),
                ],
                axis=1,
                join="inner",
            ).dropna()

            for session, row in df_xy.iterrows():
                rows.append({
                    "Metric": metric,
                    "Network": network,
                    "Session": session,
                    "Value100": row["Value100"],
                    "Value200": row["Value200"],
                })

    df_long = pd.DataFrame(rows)

    for metric in metrics:

        df_metric = df_long[df_long["Metric"] == metric].copy()

        x = df_metric["Value100"].to_numpy(dtype=float)
        y = df_metric["Value200"].to_numpy(dtype=float)

        mask = np.isfinite(x) & np.isfinite(y)

        if mask.sum() < 2:
            corr = np.nan
        else:
            corr = np.corrcoef(x[mask], y[mask])[0, 1]

        summary_rows.append({
            "Metric": metric,
            "Correlation100vs200": corr,
            "N": int(mask.sum()),
            "NNetworks": df_metric["Network"].nunique(),
            "NSessions": df_metric["Session"].nunique(),
        })

    df_summary = pd.DataFrame(summary_rows)

    return df_summary, df_long



def plot_global_corr_100_200(
    df_points,
    metric,
    figsize=(6, 6),
    alpha=0.6,
    s=25,
):
    df_plot = df_points[df_points["Metric"] == metric].copy()

    if df_plot.empty:
        raise ValueError(f"Nessun dato per metric={metric!r}")

    x = df_plot["Value100"].to_numpy(dtype=float)
    y = df_plot["Value200"].to_numpy(dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    corr = np.corrcoef(x, y)[0, 1] if len(x) >= 2 else np.nan

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        x,
        y,
        alpha=alpha,
        s=s,
    )

    # identity line y = x
    min_val = np.nanmin([x.min(), y.min()])
    max_val = np.nanmax([x.max(), y.max()])

    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        linewidth=1,
    )

    # regression line
    if len(x) >= 2:
        slope, intercept = np.polyfit(x, y, deg=1)
        x_line = np.linspace(min_val, max_val, 100)
        y_line = slope * x_line + intercept

        ax.plot(
            x_line,
            y_line,
            linewidth=2,
        )

    ax.set_xlabel("Schaefer 100")
    ax.set_ylabel("Schaefer 200")
    ax.set_title(
        f"{metric}: global 100 vs 200\n"
        f"r = {corr:.3f}, N = {len(x)}"
    )

    plt.tight_layout()
    plt.show()

    return corr, df_plot


################################################################################################
#  Plot top networks hbar
################################################################################################

def plot_top_bottom_networks(data_dict, title, top_n=30, mode="top"):
    '''
    Plot top or bottom networks
    Parameters:
        data (dict): data
        title (str): title of plot
        top_n (int): plot top n triplets
        mode (str): 'top' or 'bottom'
    '''
    names = []
    values = []

    for k, (score, _) in data_dict.items():
        names.append(k)
        values.append(float(score))

    names = np.array(names)
    values = np.array(values)

    idx = np.argsort(np.abs(values))

    if mode == "top":
        idx = idx[::-1][:top_n]
    elif mode == "bottom":
        idx = idx[:top_n]

    names_sel = names[idx]
    values_sel = values[idx]

    order = np.argsort(values_sel)
    names_sel = names_sel[order]
    values_sel = values_sel[order]

    plt.figure(figsize=(8, 6))
    plt.barh(names_sel, values_sel, color='indianred')

    plt.xlabel("mean count Syn ")
    plt.ylabel("Network")
    plt.title(title)

    plt.tight_layout()
    plt.show()

def plot_ranking(ranking_syn, title, top_n):
    '''
    Plot horizental top n triplets
    Parameters:
        ranking_syn (df): ranked triplets
        title (str): title of plot
        top_n (int): plot top n triplets
    '''
    fig, ax = plt.subplots(figsize=(8,10), sharey=False)

    if len(ranking_syn) > top_n :
        print('cropping results')
        ranking_syn = ranking_syn[:top_n]
    ax.barh(ranking_syn["networks"], ranking_syn["slope"], color="indianred")
    ax.invert_yaxis()

    ax.set_xlabel("Slope")
    ax.set_title("Synergy")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_ranking_red_syn(ranking_red, 
                         ranking_syn, 
                         title, 
                         criteria_ranking='slope',
                         key='networks'):
    '''
    Plot top 30 triplets with steepest slopes of regression
    Parameters:
        ranking_red (df) : result df of redundancy
        ranking_syn (df) : result df of synergy
        title (str) : Title of plot
        key (str): key of result df, "networks" when working with network triplets, 
                    "regions" when working with regions triplets
    '''
    fig, axes = plt.subplots(1, 2, figsize=(14,6), sharey=False)

    # red
    if len(ranking_red) > 30 :
        print('cropping results')
        ranking_red = ranking_red[:30]
    ax = axes[0]
    ax.barh(ranking_red[key], ranking_red[criteria_ranking], color="indianred")
    ax.invert_yaxis()

    for i, (s, p) in enumerate(zip(ranking_red[criteria_ranking], ranking_red["pval_corr"])):
        ax.text(s, i, f"  p={p:.3g}", va="center")

    ax.set_xlabel(criteria_ranking)
    ax.set_ylabel("Networks")
    ax.set_title("Redundancy")

    # syn
    if len(ranking_syn) > 30 :
        print('cropping results')
        ranking_syn = ranking_syn[:30]
    ax = axes[1]
    ax.barh(ranking_syn[key], ranking_syn[criteria_ranking], color="cornflowerblue")
    ax.invert_yaxis()

    for i, (s, p) in enumerate(zip(ranking_syn[criteria_ranking], ranking_syn["pval_corr"])):
        ax.text(s, i, f"  p={p:.3g}", va="center")

    ax.set_xlabel(criteria_ranking)
    ax.set_title("Synergy")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()




def split_positive_negative_df(df, 
                            column="slope"):
    """
    Separa i risultati in positivi e negativi
    usando la colonna 'slope' oppure 'slope_norm'.
    """

    positive = (
        df[df[column] > 0]
        .sort_values(column, ascending=False)
        .reset_index(drop=True)
    )

    negative = (
        df[df[column] < 0]
        .sort_values(column, ascending=True)
        .reset_index(drop=True)
    )
    return positive, negative



def plot_rankings_by_sign(
    red_results,
    syn_results,
    title,
    ranking_column="slope",
    only_significant=True,
):
    """
    1. Compute rankings Red e Syn
    2. Separate positive and negative slopes
    3. Creates a graph for positives
    4. Creates a graph for negatives
    """

    # Ranking Red
    red_df = get_ranked_res_robust(
        red_results,
        ranking_by=ranking_column,
        only_significant=only_significant,
    )

    # Ranking Syn
    syn_df = get_ranked_res_robust(
        syn_results,
        ranking_by=ranking_column,
        only_significant=only_significant,
    )

    # Separazione positivi e negativi
    red_positive, red_negative = split_positive_negative_df(
        red_df,
        column=ranking_column,
    )

    syn_positive, syn_negative = split_positive_negative_df(
        syn_df,
        column=ranking_column,
    )

    print(f"\n{title}")
    print(f"Red positive: {len(red_positive)}")
    print(f"Red negative: {len(red_negative)}")
    print(f"Syn positive: {len(syn_positive)}")
    print(f"Syn negative: {len(syn_negative)}")

    # Plot slope positive
    if not red_positive.empty or not syn_positive.empty:
        plot_ranking_red_syn(
            red_positive,
            syn_positive,
            f"{title} - Positive slopes",
            criteria_ranking=ranking_column
        )
    else:
        print("Nessuna slope positiva trovata.")

    # Plot slope negative
    if not red_negative.empty or not syn_negative.empty:
        plot_ranking_red_syn(
            red_negative,
            syn_negative,
            f"{title} - Negative slopes",
            criteria_ranking=ranking_column

        )
    else:
        print("No negative slope found.")

    return {
        "Red_positive": red_positive,
        "Red_negative": red_negative,
        "Syn_positive": syn_positive,
        "Syn_negative": syn_negative,
    }

################################################################################################
#  Hypergraph triplets and pairs
################################################################################################

def plot_pair_hypergraph(df, title ,yeo17=False, node_size=2, figsize=12, color=cm.RdBu_r, alpha=0.5):
    '''
    Plot hypergraph of regression results: 
    - 2-way edges color and width by count of pair in sigificant triplets
    - size of node proportional to presence of network in significant triplets
    Parameters:
        df (df): results of regression
        title (str): title of plot
        yeo7 (bool): if True yeo7, else yeo17
    '''

    all_edges = [tuple(k.split('-')) for k in df['networks']]
    triplets = [tuple(sorted(set(t))) for t in all_edges if len(set(t)) == 3]

    all_nodes = [node for edge in all_edges for node in edge]
    node_counts = Counter(all_nodes)

    # Network Counter 
    pair_counts = Counter()
    for triplet in triplets:
        for pair in combinations(triplet, 2):
            pair_counts[tuple(sorted(pair))] += 1

    print(f"Unique pairs: {len(pair_counts)}")
    print(pair_counts)

    # build graph
    H = xgi.Hypergraph()
    if yeo17 :
        ordered_nodes = [n for n in yeo17_ordered if n in node_counts]
        H.add_nodes_from(ordered_nodes)
    else :
        H.add_nodes_from(sorted(node_counts.keys()))
    pairs = list(pair_counts.keys())
    counts = np.array([pair_counts[p] for p in pairs])

    H.add_edges_from(pairs)

    edge_ids = list(H.edges)

    pos = xgi.circular_layout(H)

    node_size_list = [node_counts.get(n, 1) * node_size for n in H.nodes] # node size

    # width by count 
    min_c, max_c = counts.min(), counts.max()
    if max_c > min_c:
        norm_widths = 0.5 + 10 * (counts - min_c) / (max_c - min_c)
    else:
        norm_widths = np.full_like(counts, 3.0, dtype=float)

    dyad_lw_dict = {eid: norm_widths[i] for i, eid in enumerate(edge_ids)}

    # color by count
    norm = mcolors.Normalize(vmin=min_c, vmax=max_c)
    cmap = color

    dyad_color_dict = {id_p: (*cmap(norm(counts[i]))[:3], alpha)for i, id_p in enumerate(edge_ids)}

    # Plot
    fig, ax = plt.subplots(figsize=(figsize, figsize))

    xgi.draw(
        H,
        pos=pos,
        ax=ax,
        node_size=node_size_list,
        #node_fc='steelblue',
        node_ec='grey',
        node_lw=1.5,
        node_labels=True,
        edge_fc={},          
        hull=False,
        rescale_sizes=False,
        dyad_color=dyad_color_dict,
        dyad_lw=dyad_lw_dict,
    )

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array(counts)
    cbar = plt.colorbar(sm, ax=ax, shrink=0.75, pad=0.02, label='Pair count')
    cbar.set_ticks([min_c, max_c])
    cbar.set_ticklabels([str(int(min_c)), str(int(max_c))])

    ax.set_title(title,fontsize=15, pad=20)
    plt.tight_layout()
    plt.show()
