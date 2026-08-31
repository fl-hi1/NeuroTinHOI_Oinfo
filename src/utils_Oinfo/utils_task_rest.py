import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations_with_replacement
from collections import defaultdict

from utils_Oinfo.utils_preprocessing import build_network_database

################################################################################################
#  Count diff task and rest
################################################################################################

def count_switch(task, rest):
    '''
    Parameters :
        task (dict): oinfo matrix computed on task
        rest (dict) : oinfo matrix computed on rest
    Returns :
        count (dict): count oinfo matrix (1 if diff metric, 0 if same)
    '''
    count = {}
    for subj in task.keys():
        print(f'Computing subject {subj}')
        count[subj] = {}
        for session in task[subj].keys():
            count[subj][session] = {}
            for metric in task[subj][session].keys():

                task_matrix = task[subj][session][metric]
                rest_matrix = rest[subj][session][metric]

                # Bool mask
                task_zero = task_matrix == 0
                rest_zero = rest_matrix == 0
                # diff
                switches = task_zero != rest_zero

                count[subj][session][metric] = switches
    return count


def switches_network(switches, yeo_rois, yeo_net, metrics=['Red', 'Syn']):
    '''
    Parameters :
        switches (dict): count matrix
    Returns :
        results (dict): for each metric, networks
            - counts of switch regions global mean
            - counts of switch region at session-level
            - counts of switch std
    '''
    results = {metric: {} for metric in metrics}

    nb_comb = 3
    for net_comb in sorted(combinations_with_replacement(yeo_net.keys(), nb_comb)):
        df = build_network_database(switches,yeo_rois, yeo_net, list(net_comb))
        for metric in metrics:
        
            df_metric = df[df.Metric == metric].copy()
            df_metric = df_metric.dropna(subset=["Value", "Session", "Subject"])
            df_metric = df_metric.reset_index(drop=True)      

            key = "-".join(sorted(net_comb))
            results[metric][key] = (df_metric.groupby('Session')['Value'].sum().mean(),
                                    df_metric.groupby('Session')['Value'].sum(),
                                    df_metric.groupby('Session')['Value'].std() )

    return results


def get_mean(oinfo1, oinfo2=None):

    result = defaultdict(lambda: defaultdict(list))

    for subject, sessions in oinfo1.items():
        for session, metrics in sessions.items():
            for metric, value in metrics.items():
                # value is 200x200x200 matrix
                if oinfo2 != None:
                    value = value - oinfo2[subject][session][metric]
                mean_val = np.nanmean(value)
                var_val = np.nanvar(value)

                ratio = mean_val / var_val if var_val != 0 else np.nan

                result[session][metric].append(ratio)

    result = dict(result)
    return result

################################################################################################
#  Plots
################################################################################################

def plot_top_bottom_networks(data_dict, top_n=30, mode="top"):
    '''
    Parameters :
        data_dict (dict): per network count of switches, global, session-level and std
        top_n (int) : top n network
        mode (str) :plots "top" or "bottom" networks
    '''
    names = []
    values = []

    for k, (score, _,_) in data_dict.items():
        names.append(k)
        values.append(float(score))

    names = np.array(names)
    values = np.array(values)

    idx = np.argsort(np.abs(values))

    if mode == "top":
        idx = idx[::-1][:top_n]
        title = f"Top {top_n} networks"
    elif mode == "bottom":
        idx = idx[:top_n]
        title = f"Bottom {top_n} networks"
    else:
        raise ValueError("mode must be 'top' or 'bottom'")

    names_sel = names[idx]
    values_sel = values[idx]

    order = np.argsort(values_sel)
    names_sel = names_sel[order]
    values_sel = values_sel[order]

    plt.figure(figsize=(8, 6))
    plt.barh(names_sel, values_sel, color='indianred')

    plt.xlabel("Mean nb ")
    plt.ylabel("Network")
    plt.title(title)

    plt.tight_layout()
    plt.show()


def plot_switches_session_level(data_dict, top_n=5):
    '''
    Parameters :
        data_dict (dict): per network count of switches, global, session-level and std
        top_n (int) : top n network
    '''
    names = []
    scores = []

    for k, (score, _, _) in data_dict.items():
        names.append(k)
        scores.append(float(score))

    names = np.array(names)
    scores = np.array(scores)

    idx = np.argsort(np.abs(scores))[::-1][:top_n]
    selected_names = names[idx]

    plt.figure(figsize=(10, 6))

    for name in selected_names:
        _, series, stds = data_dict[name]

        x = np.arange(len(series))
        y = series.values

        #mean = np.mean(y)

        plt.plot(x, y, label=name)

        plt.fill_between(x, y - 3 * stds, y + 3 * stds, alpha=0.15)

    session_labels = series.index.tolist()
    plt.xticks(np.arange(len(session_labels)), session_labels, rotation=45)

    plt.xlabel("Session")
    plt.ylabel("Value")
    plt.title(f"Top {top_n} networks session-level (±3 std)")

    plt.grid(alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


###Legacy

# def plot_switches_session_level(data_dict, top_n=5):
#     '''
#     Parameters :
#         data_dict (dict): per network count of switches, global, session-level and std
#         top_n (int) : top n network
#     '''
#     names = []
#     scores = []

#     for k, (score, _, _) in data_dict.items():
#         names.append(k)
#         scores.append(float(score))

#     names = np.array(names)
#     scores = np.array(scores)

#     idx = np.argsort(np.abs(scores))[::-1][:top_n]
#     selected_names = names[idx]

#     plt.figure(figsize=(10, 6))

#     for name in selected_names:
#         _, series, stds = data_dict[name]

#         x = np.arange(len(series))
#         y = series.values

#         #mean = np.mean(y)

#         plt.plot(x, y, label=name)

#         plt.fill_between(x, y - 3 * stds, y + 3 * stds, alpha=0.15)

#     session_labels = series.index.tolist()
#     plt.xticks(np.arange(len(session_labels)), session_labels, rotation=45)

#     plt.xlabel("Session")
#     plt.ylabel("Value")
#     plt.title(f"Top {top_n} networks session-level (±3 std)")

#     plt.grid(alpha=0.5)
#     plt.legend()
#     plt.tight_layout()
#     plt.show()
