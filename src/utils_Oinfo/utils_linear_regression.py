import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations_with_replacement
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.cm as cm
import xgi
from utils_Oinfo.utils_preprocessing import build_network_database

SESSIONS = ['V01', 'V02', 'V03', 'V04', 'V05', 'V06', 'V07', 'V08', 'V09', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15']
SUBJECT_IDS = ['002GNV', '003GNV', '004GNV', '005GNV', '008GNV', '012GNV', '013GNV', '016GNV', '020GNV', '021GNV', 
               '023GNV', '025GNV', '026GNV', '034GNV', '037GNV', '041GNV', '043GNV', '048GNV', '049GNV', '054GNV', '056GNV']


################################################################################################
# Linear Regression 
################################################################################################

def linear_regression_oinfo(oinfo, yeo_rois, yeo_net, projected=True, metrics=['Red', 'Syn']):
    '''
    Performs linear regression on oinfo triplets/pairs networks
    Parameters :
        oinfo (dict): oinfo matrix
        projected (bool) : True, working on projected pairs
                           False, working on original triplets 
    Returns :
        results (dict): linear regression res, mean of oinfo
    '''
    results = {metric: {} for metric in metrics}
    
    # Choose combination size
    nb_comb = 2 if projected else 3
    
    for net_comb in sorted(combinations_with_replacement(yeo_net.keys(), nb_comb)):
        df = build_network_database(oinfo, yeo_rois, yeo_net, list(net_comb))

        X = [int(session[1:]) for session in SESSIONS]
        X = sm.add_constant(X)
        
        for metric in metrics:
            y = df[df.Metric == metric].groupby('Session')['Value'].mean()
            
            model = sm.OLS(y, X)
            res = model.fit()
            
            key = "-".join(sorted(net_comb))
            results[metric][key] = (res, np.mean(y))

    return results

################################################################################################
# Linear Mixed Model 
################################################################################################

def LMM_oinfo(oinfo,yeo_rois, yeo_net, projected=True, subjects=SUBJECT_IDS, metrics=['Red', 'Syn']):
    
    results = {metric: {} for metric in metrics}

    nb_comb = 2 if projected else 3
    for net_comb in sorted(combinations_with_replacement(yeo_net.keys(), nb_comb)):
        print(f'net comb:{net_comb}')
        df = build_network_database(oinfo,yeo_rois, yeo_net, list(net_comb))
        df = df[df['Subject'].isin(subjects)]
        
        for metric in metrics:
        
            df_metric = df[df.Metric == metric].copy()
            df_metric = df_metric.dropna(subset=["Value", "Session", "Subject"])
            df_metric = df_metric.reset_index(drop=True) 
            
            df_metric['Session'] = df_metric['Session'].map(lambda ses : int(ses[1:]))
            model = smf.mixedlm("Value ~ Session", df_metric, groups=df_metric["Subject"]) 
            res = model.fit()

            key = "-".join(sorted(net_comb))
            results[metric][key] = (res, df_metric.groupby('Session')['Value'].mean().mean(),
                                    df_metric.groupby('Session')['Value'].mean())

    return results



def LMM_oinfo_robust(
    oinfo,
    yeo_rois,
    yeo_net,
    projected=True,
    subjects=SUBJECT_IDS,
    metrics=["Red", "Syn"],
):
    results = {metric: {} for metric in metrics}

    nb_comb = 2 if projected else 3

    for net_comb in sorted(
        combinations_with_replacement(yeo_net.keys(), nb_comb)
    ):
        print(f"net comb: {net_comb}")

        df = build_network_database(
            oinfo,
            yeo_rois,
            yeo_net,
            list(net_comb),
        )

        df = df[df["Subject"].isin(subjects)]
        key = "-".join(sorted(net_comb))

        for metric in metrics:

            df_metric = df[df["Metric"] == metric].copy()

            df_metric["Value"] = pd.to_numeric(
                df_metric["Value"],
                errors="coerce",
            )

            df_metric = df_metric.dropna(
                subset=["Value", "Session", "Subject"]
            )

            df_metric = df_metric.reset_index(drop=True)

            if df_metric.empty:
                print(f"Skip {key} | {metric}: df_metric vuoto")
                results[metric][key] = (None, np.nan, pd.Series(dtype=float))
                continue

            df_metric["Session"] = df_metric["Session"].map(
                lambda ses: int(str(ses)[1:])
            )

            df_metric = df_metric.dropna(
                subset=["Session"]
            )

            if df_metric["Subject"].nunique() < 2:
                print(
                    f"Skip {key} | {metric}: "
                    f"meno di 2 soggetti validi"
                )
                results[metric][key] = (
                    None,
                    np.nan,
                    df_metric.groupby("Session")["Value"].mean(),
                )
                continue

            if df_metric["Session"].nunique() < 2:
                print(
                    f"Skip {key} | {metric}: "
                    f"meno di 2 sessioni valide"
                )
                results[metric][key] = (
                    None,
                    np.nan,
                    df_metric.groupby("Session")["Value"].mean(),
                )
                continue

            if df_metric["Value"].nunique() < 2:
                print(
                    f"Skip {key} | {metric}: "
                    f"Value costante"
                )
                results[metric][key] = (
                    None,
                    df_metric["Value"].mean(),
                    df_metric.groupby("Session")["Value"].mean(),
                )
                continue

            try:
                ##Actually running the model
                model = smf.mixedlm(
                    "Value ~ Session",
                    df_metric,
                    groups=df_metric["Subject"],
                )
                res = model.fit()
                session_means = df_metric.groupby("Session")["Value"].mean()
                results[metric][key] = (
                    res,
                    session_means.mean(), #for normalization
                    session_means
                    )

            except Exception as exc:
                print(
                    f"Skip {key} | {metric}: errore nel fit LMM -> {exc}"
                )

                session_means = df_metric.groupby("Session")["Value"].mean()

                results[metric][key] = (
                    None,
                    session_means.mean(), 
                    session_means,
                )

    return results


################################################################################################
# Ranking P-values
################################################################################################

def get_ranked_res(results, ranking_by='slope_norm', only_significant=True, threshold=None):
    '''
    Get ranked results of lMM
    Parameters:
        results (dict): results of lmm
        ranking_by (str): 'slope_norm' or 'slope', 
        'slope_norm' is slope divided by mean of 15 data points
        only_significant (bool): metric 'Syn' or 'Red'
        threshold (int): disregards significant triplets with less than threshold mean of 15 data points
    '''
    
    keys = list(results.keys())
    print(keys) 

    pvals = np.array([results[k][0].pvalues.iloc[1] for k in keys], dtype=float)

    mask = ~np.isnan(pvals)

    pvals_corr = np.full_like(pvals, np.nan, dtype=float)
    reject = np.full_like(pvals, False, dtype=bool)

    reject_nonan, pvals_corr_nonan, _, _ = multipletests(pvals[mask], method="fdr_bh",alpha=0.05,)

    pvals_corr[mask] = pvals_corr_nonan
    reject[mask] = reject_nonan

    n_total = mask.sum() # number of valid p-values
    n_significant = reject.sum() # number of rejected 
    print(f"Significant p-values: {n_significant} / {n_total}")

    if only_significant:
        ranked_results = [{"networks": k, "slope": res[0].params.iloc[1],'slope_norm': res[0].params.iloc[1]/res[1],
                           'session-level':res[2], 'mean':res[1],
                           "pval": res[0].pvalues.iloc[1], "pval_corr": pcorr, "result": res[0]}
                        for k, res, r, pcorr in zip(keys, results.values(), reject, pvals_corr)if r]
    else :
        ranked_results = [{"networks": k, "slope": res[0].params.iloc[1], "slope_norm": res[0].params.iloc[1]/res[1],
                           'session-level':res[2], 'mean':res[1],
                           "pval": res[0].pvalues.iloc[1], "pval_corr": pcorr, "result": res[0]}
                        for k, res, r, pcorr in zip(keys, results.values(), reject, pvals_corr)]
    
    print('ranking by slope')
    ranked_results.sort(key=lambda x: abs(x[ranking_by]), reverse=True)

    df = pd.DataFrame(ranked_results)
    if threshold is not None:
        df = df[df['mean'] > threshold]
        print(f'After tresholding : {len(df)}')

    return df



def get_ranked_res_robust(
    results,
    ranking_by="slope_norm",
    only_significant=True,
    threshold=None,
):
    """
    Get ranked results of LMM.

    Parameters
    ----------
    results : dict
        Results of LMM. Each entry should be:
            key -> (res, mean_value, session_level)

        where res can also be None if the LMM failed or was skipped.

    ranking_by : str
        'slope_norm' or 'slope'.

    only_significant : bool
        If True, keep only FDR-significant triplets.

    threshold : float or None
        Disregards triplets with mean <= threshold.
    """

    keys = list(results.keys())
    print(keys)

    valid_keys = []
    valid_results = []
    pvals = []

    for k in keys:
        res_tuple = results[k]
        model_res = res_tuple[0]

        if model_res is None:
            continue

        try:
            pval = model_res.pvalues.iloc[1]
            slope = model_res.params.iloc[1]
        except Exception:
            continue

        if np.isnan(pval) or np.isnan(slope):
            continue

        valid_keys.append(k)
        valid_results.append(res_tuple)
        pvals.append(pval)

    pvals = np.asarray(pvals, dtype=float)

    if len(pvals) == 0:
        print("No valid LMM results found.")
        return pd.DataFrame(
            columns=[
                "networks",
                "slope",
                "slope_norm",
                "session-level",
                "mean",
                "pval",
                "pval_corr",
                "result",
            ]
        )

    reject, pvals_corr, _, _ = multipletests(
        pvals,
        method="fdr_bh",
        alpha=0.05,
    )

    n_total = len(pvals)
    n_significant = reject.sum()

    print(f"Significant p-values: {n_significant} / {n_total}")

    ranked_results = []

    for k, res_tuple, is_significant, pcorr in zip(
        valid_keys,
        valid_results,
        reject,
        pvals_corr,
    ):

        if only_significant and not is_significant:
            continue

        model_res = res_tuple[0]
        mean_value = res_tuple[1]
        session_level = res_tuple[2]

        slope = model_res.params.iloc[1]
        pval = model_res.pvalues.iloc[1]

        if mean_value is None or np.isnan(mean_value) or mean_value == 0:
            slope_norm = np.nan
        else:
            slope_norm = slope / mean_value

        ranked_results.append({
            "networks": k,
            "slope": slope,
            "slope_norm": slope_norm,
            "session-level": session_level,
            "mean": mean_value,
            "pval": pval,
            "pval_corr": pcorr,
            "result": model_res,
        })

    df = pd.DataFrame(ranked_results)

    if df.empty:
        print("No ranked results after filtering.")
        return df

    if threshold is not None:
        df = df[df["mean"] > threshold]
        print(f"After thresholding: {len(df)}")

    if ranking_by not in df.columns:
        raise ValueError(
            f"ranking_by={ranking_by!r} non valido. "
            f"Colonne disponibili: {list(df.columns)}"
        )

    print(f"ranking by {ranking_by}")

    df = df.sort_values(
        by=ranking_by,
        key=lambda x: np.abs(x),
        ascending=False,
    ).reset_index(drop=True)

    return df



def ranked_results_regions(folder_path, metric='Syn',only_significant=True):
    '''
    Parameters :
        folder_path (str): path to LMM region results
        metric (str) : 'Syn' or 'Red'
        only_significant (bool) : True, keep only significant triplets 
    Returns :
        final_df (df): ranked by steepest slopes df of region triplets 
    '''
    all_dfs = []

    for fname in os.listdir(folder_path):
        if not fname.endswith(".pkl"): 
            continue

        fp = os.path.join(folder_path, fname)

        with open(fp, 'rb') as f:
            results = pickle.load(f)

        df = get_ranked_res(results[metric], only_significant=only_significant)

        df = df.rename(columns={"networks": "regions"})

        network_name = os.path.splitext(fname)[0]
        df["networks"] = network_name

        all_dfs.append(df)

    final_df = pd.concat(all_dfs, ignore_index=True)

    return final_df.sort_values(by='slope_norm', axis=0, ascending=False, key=abs)

################################################################################################
# Plot top 30 networks red and syn
################################################################################################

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




def split_positive_negative(df, 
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
    red_positive, red_negative = split_positive_negative(
        red_df,
        column=ranking_column,
    )

    syn_positive, syn_negative = split_positive_negative(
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
        print("Nessuna slope negativa trovata.")

    return {
        "Red_positive": red_positive,
        "Red_negative": red_negative,
        "Syn_positive": syn_positive,
        "Syn_negative": syn_negative,
    }


def plot_hypergraph(
    df,
    title,
    yeo17=False,
    nodesize=2,
    figsize=12,
    color=cm.RdBu_r,
    alpha=0.5,
):
    """
    Plot hypergraph of regression results.

    - 3-way edges colored by triplet slopes
    - 2-way edges colored by slope of netA-netA-netB
    - node size proportional to network presence
    - colormap centered at zero
    """

    yeo17_ordered = [
        "DorsAttnA", "DorsAttnB",
        "DefaultA", "DefaultB", "DefaultC", "TempPar",
        "ContA", "ContB", "ContC",
        "LimbicA", "LimbicB",
        "SomMotA", "SomMotB",
        "SalVentAttnA", "SalVentAttnB",
        "VisCent", "VisPeri",
    ]

    all_edges = [tuple(k.split("-")) for k in df["networks"]]
    slopes = df["slope"].values

    all_nodes = [
        node
        for edge in all_edges
        for node in edge
    ]

    node_counts = Counter(all_nodes)

    # separate netA-netA-netB and netA-netB-netC
    mask_t = np.array([
        len(set(t)) == 3
        for t in all_edges
    ])

    mask_p = np.array([
        len(set(t)) == 2
        for t in all_edges
    ])

    triplets = [
        tuple(sorted(set(t)))
        for t, m in zip(all_edges, mask_t)
        if m
    ]

    pairs = [
        tuple(sorted(set(t)))
        for t, m in zip(all_edges, mask_p)
        if m
    ]

    slopes_t = slopes[mask_t]
    slopes_p = slopes[mask_p]

    print(f"Triplets: {len(triplets)}, Pairs: {len(pairs)}")

    H = xgi.Hypergraph()

    if yeo17:
        ordered_nodes = [
            n
            for n in yeo17_ordered
            if n in node_counts
        ]
        H.add_nodes_from(ordered_nodes)
    else:
        H.add_nodes_from(sorted(node_counts.keys()))

    H.add_edges_from(triplets)
    H.add_edges_from(pairs)

    pos = xgi.circular_layout(H)

    node_size_list = [
        node_counts.get(n, 1) * nodesize
        for n in H.nodes
    ]

    all_slopes = np.concatenate([
        slopes_t,
        slopes_p,
    ])

    # ------------------------------------------------------------
    # Colormap Red-Blue centrata a zero
    # ------------------------------------------------------------
    vmax_abs = np.nanmax(np.abs(all_slopes))

    if vmax_abs == 0 or np.isnan(vmax_abs):
        vmax_abs = 1.0

    norm = mcolors.TwoSlopeNorm(
        vmin=-vmax_abs,
        vcenter=0.0,
        vmax=vmax_abs,
    )

    cmap = color

    triplet_ids = list(H.edges)[:len(triplets)]
    pair_ids = list(H.edges)[len(triplets):]

    edge_fc_dict = {
        id_t: cmap(norm(slopes_t[i]))
        for i, id_t in enumerate(triplet_ids)
    }

    dyad_color_dict = {
        id_p: (*cmap(norm(slopes_p[i]))[:3], alpha)
        for i, id_p in enumerate(pair_ids)
    }

    fig, ax = plt.subplots(
        figsize=(figsize, figsize)
    )

    xgi.draw(
        H,
        pos=pos,
        ax=ax,
        node_size=node_size_list,
        node_ec="grey",
        node_lw=1.5,
        node_labels=False,
        edge_fc=edge_fc_dict,
        alpha=alpha,
        hull=False,
        rescale_sizes=False,
        dyad_color=dyad_color_dict,
    )

    for node, (x, y) in pos.items():
        ax.text(
            x,
            y,
            str(node),
            fontsize=11,
            ha="center",
            va="center",
            color="black",
        )

    # colorbar centrata a 0
    sm = cm.ScalarMappable(
        cmap=cmap,
        norm=norm,
    )

    sm.set_array(all_slopes)

    cbar = plt.colorbar(
        sm,
        ax=ax,
        shrink=0.75,
        pad=0.02,
        label="Slope",
    )

    cbar.ax.tick_params(labelsize=14)
    cbar.set_label("Slope", fontsize=16)

    tick_values = [
        -vmax_abs,
        0.0,
        vmax_abs,
    ]

    cbar.set_ticks(tick_values)
    cbar.set_ticklabels([
        f"{-vmax_abs:.1e}",
        "0",
        f"{vmax_abs:.1e}",
    ])

    ax.set_title(
        title,
        fontsize=16,
        pad=20,
    )

    plt.tight_layout()
    plt.show()
    
#######################################################
# def plot_ranking_red_syn(ranking_red, 
#                          ranking_syn, 
#                          title, 
#                          criteria_ranking='slope',
#                          key='networks'):
#     '''
#     Plot top 30 triplets with steepest slopes of regression
#     Parameters:
#         ranking_red (df) : result df of redundancy
#         ranking_syn (df) : result df of synergy
#         title (str) : Title of plot
#         key (str): key of result df, "networks" when working with network triplets, 
#                     "regions" when working with regions triplets
#     '''
#     fig, axes = plt.subplots(1, 2, figsize=(14,6), sharey=False)

#     # red
#     if len(ranking_red) > 30 :
#         print('cropping results')
#         ranking_red = ranking_red[:30]
#     ax = axes[0]
#     ax.barh(ranking_red[key], ranking_red[criteria_ranking], color="indianred")
#     ax.invert_yaxis()

#     for i, (s, p) in enumerate(zip(ranking_red[criteria_ranking], ranking_red["pval_corr"])):
#         ax.text(s, i, f"  p={p:.3g}", va="center")

#     ax.set_xlabel(criteria_ranking)
#     ax.set_ylabel("Networks")
#     ax.set_title("Redundancy")

#     # syn
#     if len(ranking_syn) > 30 :
#         print('cropping results')
#         ranking_syn = ranking_syn[:30]
#     ax = axes[1]
#     ax.barh(ranking_syn[key], ranking_syn[criteria_ranking], color="cornflowerblue")
#     ax.invert_yaxis()

#     for i, (s, p) in enumerate(zip(ranking_syn[criteria_ranking], ranking_syn["pval_corr"])):
#         ax.text(s, i, f"  p={p:.3g}", va="center")

#     ax.set_xlabel(criteria_ranking)
#     ax.set_title("Synergy")
#     plt.suptitle(title)
#     plt.tight_layout()
#     plt.show()

