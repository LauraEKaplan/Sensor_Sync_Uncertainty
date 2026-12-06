from pathlib import Path
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

ARCHIVES = ["11673645", "11673717"]
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]

rows = []

def correlation(x, y, mask):

    valid = (
        mask
        & np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    result = {
        "n_samples": len(x),
        "pearson_r": np.nan,
        "spearman_r": np.nan,
        "eye_rms": np.nan,
        "head_rms": np.nan
    }

    if len(x) < 30:
        return result

    result["eye_rms"] = np.sqrt(
        np.mean(x ** 2)
    )

    result["head_rms"] = np.sqrt(
        np.mean(y ** 2)
    )

    if np.std(x) == 0 or np.std(y) == 0:
        return result

    result["pearson_r"] = pearsonr(x, y)[0]
    result["spearman_r"] = spearmanr(x, y)[0]

    return result

for archive in ARCHIVES:

    files = sorted(
        (ROOT / archive).rglob("*.mat")
    )

    for f in tqdm(files, desc=archive):

        d = loadmat(
            f, simplify_cells=True
        )["ProcessData"]

        p = int(d["PrIdx"])
        tr = int(d["TrIdx"])

        c = np.asarray(
            d["ETG"]["Confidence"],
            dtype=float
        ).ravel()

        y = np.asarray(
            d["ETG"]["Labels"]
        ).ravel()

        signals = {
            "azimuth": (
                np.asarray(
                    d["ETG"]["Az_Vel"]
                ).ravel(),
                np.asarray(
                    d["IMU"]["Az_Vel"]
                ).ravel()
            ),
            "elevation": (
                np.asarray(
                    d["ETG"]["El_Vel"]
                ).ravel(),
                np.asarray(
                    d["IMU"]["El_Vel"]
                ).ravel()
            ),
            "speed": (
                np.asarray(
                    d["ETG"]["EIH_vel"]
                ).ravel(),
                np.asarray(
                    d["IMU"]["Head_Vel"]
                ).ravel()
            )
        }

        confidence_valid = (
            np.isfinite(c)
            & (c >= 0)
            & (c <= 1)
        )

        subsets = {
            "all": np.ones(len(c), dtype=bool)
        }

        for threshold in THRESHOLDS:

            subsets[f"confidence_{threshold}"] = (
                confidence_valid
                & (c >= threshold)
            )

        base = (
            confidence_valid
            & (c >= 0.3)
        )

        subsets["nonzero_labels"] = (
            base & (y != 0)
        )

        for label in np.unique(y):

            subsets[f"label_{int(label)}"] = (
                base & (y == label)
            )

        for axis, (eye, head) in signals.items():

            for subset, mask in subsets.items():

                rows.append({
                    "archive": archive,
                    "participant": p,
                    "trial": tr,
                    "axis": axis,
                    "subset": subset,
                    **correlation(eye, head, mask)
                })

df = pd.DataFrame(rows)

df.to_csv(
    TABLES / "eye_head_correlations.csv",
    index=False
)

summary = (
    df.groupby(["archive", "axis", "subset"])
    .agg(
        recordings=("pearson_r", "count"),
        mean_pearson=("pearson_r", "mean"),
        median_pearson=("pearson_r", "median"),
        sd_pearson=("pearson_r", "std"),
        median_spearman=("spearman_r", "median"),
        total_samples=("n_samples", "sum")
    )
    .reset_index()
)

summary.to_csv(
    TABLES / "eye_head_correlation_summary.csv",
    index=False
)

print("\n=== PRIMARY CORRELATION RESULTS ===")

primary = df[df.subset == "confidence_0.3"]

print(
    primary.groupby(["archive", "axis"])[
        "pearson_r"
    ].describe().to_string()
)

print("\n=== CORRELATION BY GAZE LABEL ===")

print(
    summary[
        summary.subset.str.startswith("label_")
    ].to_string(index=False)
)

print("\n=== CONFIDENCE SENSITIVITY ===")

print(
    summary[
        summary.subset.str.startswith("confidence_")
    ].to_string(index=False)
)

# Participant-level summaries

participant = (
    primary.groupby(
        ["archive", "participant", "axis"]
    )[
        ["pearson_r", "spearman_r"]
    ]
    .median()
    .reset_index()
)

participant.to_csv(
    TABLES / "participant_eye_head_correlations.csv",
    index=False
)

print("\n=== PARTICIPANT-LEVEL CORRELATIONS ===")

print(
    participant.groupby(["archive", "axis"])[
        "pearson_r"
    ].describe().to_string()
)

# Paired comparison between archive versions

paired = primary.pivot(
    index=["participant", "trial", "axis"],
    columns="archive",
    values="pearson_r"
).reset_index()

paired["difference_B_minus_A"] = (
    paired["11673717"] - paired["11673645"]
)

paired.to_csv(
    TABLES / "paired_correlation_comparison.csv",
    index=False
)

print("\n=== ARCHIVE CORRELATION DIFFERENCES ===")

print(
    paired.groupby("axis")[
        "difference_B_minus_A"
    ].describe().to_string()
)

# Figure 17: recording-level correlations

fig, ax = plt.subplots(figsize=(10, 6))

data = []
names = []

for archive in ARCHIVES:

    for axis in ["azimuth", "elevation", "speed"]:

        values = primary.loc[
            (primary.archive == archive)
            & (primary.axis == axis),
            "pearson_r"
        ].dropna()

        data.append(values)
        names.append(f"{archive}\n{axis}")

ax.boxplot(data)
ax.set_xticks(range(1, len(names) + 1))
ax.set_xticklabels(names, rotation=25)
ax.axhline(0, linestyle="--", color="gray")
ax.set_ylabel("Pearson correlation")
ax.set_title("Eye–Head Velocity Correlations")

plt.tight_layout()

plt.savefig(
    FIGURES / "17_eye_head_correlations.png",
    dpi=300
)

plt.close()

# Figure 18: correlation by numerical gaze label

for archive in ARCHIVES:

    g = summary[
        (summary.archive == archive)
        & summary.subset.str.startswith("label_")
    ]

    plt.figure(figsize=(9, 5))

    for axis in ["azimuth", "elevation", "speed"]:

        a = g[g.axis == axis]

        plt.plot(
            a.subset,
            a.median_pearson,
            marker="o",
            label=axis
        )

    plt.axhline(0, linestyle="--", color="gray")
    plt.ylabel("Median recording-level correlation")
    plt.xlabel("Numerical gaze label")
    plt.title(f"Eye–Head Correlations: {archive}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"18_label_correlations_{archive}.png",
        dpi=300
    )

    plt.close()

print("\nAll correlation statistics saved.")
