import numpy as np
import matplotlib as plt
from scipy.stats import pearsonr, t

def plot_oinfo_gsr_boxplots(
    data_pre,
    data_post,
    metric="Red",
    subject="all",
):
    common_subjects = sorted(set(data_pre) & set(data_post))

    if subject == "all":
        subjects_to_plot = common_subjects
    else:
        if subject not in common_subjects:
            raise ValueError(
                f"Il soggetto {subject!r} non è presente "
                "in entrambi i dataset."
            )
        subjects_to_plot = [subject]

    # Trova le sessioni comuni.
    sessions = sorted({
        session
        for subj in subjects_to_plot
        for session in (
            set(data_pre[subj]) & set(data_post[subj])
        )
    })

    box_stats = []
    positions = []
    box_colors_index = []

    # Distanza tra i due box della stessa sessione.
    offsets = {
        "Pre-GSR": -0.18,
        "Post-GSR": 0.18,
    }

    datasets = {
        "Pre-GSR": data_pre,
        "Post-GSR": data_post,
    }

    for session_index, session in enumerate(sessions, start=1):
        for condition_index, condition in enumerate(
            ["Pre-GSR", "Post-GSR"]
        ):
            collected_values = []

            for subj in subjects_to_plot:
                dataset = datasets[condition]

                if session not in dataset[subj]:
                    continue

                session_data = dataset[subj][session]

                if metric not in session_data:
                    continue

                values = np.asarray(
                    session_data[metric],
                    dtype=float,
                ).ravel()

                values = values[np.isfinite(values)]

                if values.size > 0:
                    collected_values.append(values)

            if not collected_values:
                continue

            values = np.concatenate(collected_values)

            q1, median, q3 = np.percentile(
                values,
                [25, 50, 75],
            )

            iqr = q3 - q1

            lower_limit = q1 - 1.5 * iqr
            upper_limit = q3 + 1.5 * iqr

            valid_lower = values[values >= lower_limit]
            valid_upper = values[values <= upper_limit]

            whisker_low = (
                valid_lower.min()
                if valid_lower.size
                else values.min()
            )

            whisker_high = (
                valid_upper.max()
                if valid_upper.size
                else values.max()
            )

            box_stats.append({
                "label": condition,
                "med": median,
                "q1": q1,
                "q3": q3,
                "whislo": whisker_low,
                "whishi": whisker_high,
                "fliers": [],
            })

            positions.append(
                session_index + offsets[condition]
            )

            box_colors_index.append(condition_index)

    if not box_stats:
        raise ValueError(
            f"Nessun dato trovato per metric={metric!r} "
            f"e subject={subject!r}."
        )

    fig, ax = plt.subplots(figsize=(10, 6))

    artists = ax.bxp(
        box_stats,
        positions=positions,
        widths=0.30,
        showfliers=False,
        patch_artist=True,
    )

    # Due colori assegnati automaticamente da Matplotlib.
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for patch, condition_index in zip(
        artists["boxes"],
        box_colors_index,
    ):
        patch.set_facecolor(colors[condition_index])
        patch.set_alpha(0.7)

    label = metric

    title_subject = (
        "All subjects"
        if subject == "all"
        else f"Subject {subject}"
    )

    ax.set_xticks(range(1, len(sessions) + 1))
    ax.set_xticklabels(sessions)

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Session")
    ax.set_ylabel(label)
    ax.set_title(
        f"{label} pre/post GSR — {title_subject}"
    )

    legend_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=colors[0],
            alpha=0.7,
            label="Pre-GSR",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=colors[1],
            alpha=0.7,
            label="Post-GSR",
        ),
    ]

    ax.legend(handles=legend_handles, title="")
    plt.tight_layout()
    plt.show()


def plot_tc_dtc_gsr(
    data_pre,
    data_post,
    subject="all",
    showfliers=False,
):
    """
    Plot fast boxplots for TC/DTC before and after GSR.

    Returns
    -------
    df_summary : pandas.DataFrame
        Summary statistics:
        Subject, Session, GSR, Metric, Group, N,
        Mean, Median, Std, Q1, Q3, IQR, Min, Max,
        WhiskerLow, WhiskerHigh
    """

    common_subjects = sorted(set(data_pre) & set(data_post))

    if subject == "all":
        subjects_to_plot = common_subjects
    else:
        if subject not in common_subjects:
            raise ValueError(
                f"Il soggetto {subject!r} non è presente "
                "in entrambi i dataset."
            )
        subjects_to_plot = [subject]

    sessions = sorted({
        session
        for subj in subjects_to_plot
        for session in (
            set(data_pre[subj]) & set(data_post[subj])
        )
    })

    datasets = {
        "Pre-GSR": data_pre,
        "Post-GSR": data_post,
    }

    group_order = [
        ("Pre-GSR", "TC"),
        ("Pre-GSR", "DTC"),
        ("Post-GSR", "TC"),
        ("Post-GSR", "DTC"),
    ]

    offsets = {
        ("Pre-GSR", "TC"): -0.30,
        ("Pre-GSR", "DTC"): -0.10,
        ("Post-GSR", "TC"): 0.10,
        ("Post-GSR", "DTC"): 0.30,
    }

    box_stats = []
    positions = []
    color_indices = []
    summary_rows = []

    for session_index, session in enumerate(sessions, start=1):

        for group_index, (gsr_label, metric) in enumerate(group_order):

            collected_values = []
            dataset = datasets[gsr_label]

            for subj in subjects_to_plot:

                if session not in dataset[subj]:
                    continue

                session_data = dataset[subj][session]

                if metric not in session_data:
                    continue

                values = np.asarray(
                    session_data[metric],
                    dtype=float,
                ).ravel()

                values = values[np.isfinite(values)]

                if values.size > 0:
                    collected_values.append(values)

            if not collected_values:
                continue

            values = np.concatenate(collected_values)

            q1, median, q3 = np.percentile(
                values,
                [25, 50, 75],
            )

            iqr = q3 - q1

            lower_limit = q1 - 1.5 * iqr
            upper_limit = q3 + 1.5 * iqr

            valid_lower = values[values >= lower_limit]
            valid_upper = values[values <= upper_limit]

            whisker_low = (
                valid_lower.min()
                if valid_lower.size
                else values.min()
            )

            whisker_high = (
                valid_upper.max()
                if valid_upper.size
                else values.max()
            )

            group_label = f"{gsr_label} {metric}"

            fliers = []
            if showfliers:
                fliers = values[
                    (values < whisker_low) | (values > whisker_high)
                ]

            box_stats.append({
                "label": group_label,
                "med": median,
                "q1": q1,
                "q3": q3,
                "whislo": whisker_low,
                "whishi": whisker_high,
                "fliers": fliers,
            })

            positions.append(
                session_index + offsets[(gsr_label, metric)]
            )

            color_indices.append(group_index)

            summary_rows.append({
                "Subject": subject,
                "Session": session,
                "GSR": gsr_label,
                "Metric": metric,
                "Group": group_label,
                "N": values.size,
                "Mean": np.mean(values),
                "Median": median,
                "Std": np.std(values, ddof=1) if values.size > 1 else 0.0,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Min": np.min(values),
                "Max": np.max(values),
                "WhiskerLow": whisker_low,
                "WhiskerHigh": whisker_high,
            })

    if not box_stats:
        raise ValueError(
            f"Nessun dato TC/DTC trovato per subject={subject!r}."
        )

    df_summary = pd.DataFrame(summary_rows)

    fig, ax = plt.subplots(figsize=(12, 6))

    artists = ax.bxp(
        box_stats,
        positions=positions,
        widths=0.18,
        showfliers=showfliers,
        patch_artist=True,
    )

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for patch, color_index in zip(
        artists["boxes"],
        color_indices,
    ):
        patch.set_facecolor(colors[color_index % len(colors)])
        patch.set_alpha(0.7)

    title_subject = (
        "All subjects"
        if subject == "all"
        else f"Subject {subject}"
    )

    ax.set_xticks(range(1, len(sessions) + 1))
    ax.set_xticklabels(sessions)

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Session")
    ax.set_ylabel("Value")
    ax.set_title(
        f"TC and DTC pre/post GSR — {title_subject}"
    )

    legend_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=colors[i % len(colors)],
            alpha=0.7,
            label=f"{gsr_label} {metric}",
        )
        for i, (gsr_label, metric) in enumerate(group_order)
    ]

    ax.legend(
        handles=legend_handles,
        title="Condition",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()
    plt.show()

    return df_summary



def get_xy(results_100, results_200, color="Syn"):
    x = []
    y = []

    for network_comb in results_100[color]:

        if network_comb not in results_200[color]:
            continue

        prop_100 = results_100[color][network_comb][0]
        prop_200 = results_200[color][network_comb][0]

        if np.isfinite(prop_100) and np.isfinite(prop_200):
            x.append(prop_100)
            y.append(prop_200)

    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)

def plot_corr_with_ci(ax, x, y, title, ci=0.95):

    # remove NaN / inf
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    # Pearson correlation
    r, p = pearsonr(x, y)

    print(title)
    print(f"Pearson r = {r:.3f}")
    print(f"p = {p:.3e}")
    print(f"N points = {len(x)}")
    print()

    # Linear regression
    m, b = np.polyfit(x, y, 1)

    xx = np.linspace(x.min(), x.max(), 200)
    yy = m * xx + b

    # predicted values on observed x
    y_hat = m * x + b

    n = len(x)

    # residual standard error
    residuals = y - y_hat
    s_err = np.sqrt(
        np.sum(residuals**2) / (n - 2)
    )

    # critical t
    alpha = 1 - ci
    t_val = t.ppf(
        1 - alpha / 2,
        df=n - 2
    )

    # confidence band
    x_mean = np.mean(x)
    Sxx = np.sum(
        (x - x_mean)**2
    )

    ci_band = t_val * s_err * np.sqrt(
        1 / n +
        (xx - x_mean)**2 / Sxx
    )

    lower = yy - ci_band
    upper = yy + ci_band

    # scatter
    ax.scatter(
        x,
        y,
        s=55,
        alpha=0.7
    )

    # regression line
    ax.plot(
        xx,
        yy,
        linewidth=2
    )

    # confidence band
    ax.fill_between(
        xx,
        lower,
        upper,
        alpha=0.2,
        label="95% CI"
    )

    ax.set_xlabel(
        "Schaefer 100 proportions",
        fontsize=13
    )

    ax.set_ylabel(
        "Schaefer 200 proportions",
        fontsize=13
    )

    ax.set_title(
        f"{title}\n"
        f"r = {r:.3f}, p = {p:.2e}",
        fontsize=14
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False
    )

    return r, p


