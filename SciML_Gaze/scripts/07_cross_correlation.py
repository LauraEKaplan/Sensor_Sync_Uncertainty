from pathlib import Path
from scipy.io import loadmat
from scipy.signal import correlate
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

ARCHIVES = ["11673645", "11673717"]
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]

MAX_LAG_MS = 300
MIN_PAIRS = 300

results = []
curves = []

def masked_cross_correlation(
    eye, head, eye_mask, head_mask, max_lag
):

    # Pearson correlation calculated separately
    # at each lag using valid overlapping pairs.

    mx = (
        eye_mask & np.isfinite(eye)
    ).astype(float)

    my = (
        head_mask & np.isfinite(head)
    ).astype(float)

    x = np.where(mx > 0, eye, 0.0)
    y = np.where(my > 0, -head, 0.0)

    n = len(x)
    center = n - 1

    def corr(a, b):

        full = correlate(
            a, b, mode="full", method="fft"
        )

        return full[
            center-max_lag:center+max_lag+1
        ]

    count = np.rint(corr(mx, my))
    sx = corr(x, my)
    sy = corr(mx, y)

    sxx = corr(x*x, my)
    syy = corr(mx, y*y)
    sxy = corr(x, y)

    safe_n = np.maximum(count, 1)

    covariance = sxy - sx*sy/safe_n

    vx = np.maximum(
        sxx - sx*sx/safe_n, 0
    )

    vy = np.maximum(
        syy - sy*sy/safe_n, 0
    )

    denominator = np.sqrt(vx*vy)

    r = np.full(len(count), np.nan)

    valid = (
        (count >= MIN_PAIRS)
        & (denominator > 0)
    )

    r[valid] = np.clip(
        covariance[valid]
        / denominator[valid],
        -1, 1
    )

    return r, count.astype(int)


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

        t = np.asarray(d["T"]).ravel()

        dt = np.median(np.diff(t))
        sr = 1 / dt

        max_lag = int(
            round(MAX_LAG_MS * sr / 1000)
        )

        lags = np.arange(
            -max_lag, max_lag+1
        )

        lag_ms = lags * dt * 1000

        c = np.asarray(
            d["ETG"]["Confidence"],
            dtype=float
        ).ravel()

        labels = np.asarray(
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
            )
        }

        valid_confidence = (
            np.isfinite(c)
            & (c >= 0)
            & (c <= 1)
        )

        subsets = {}

        for threshold in THRESHOLDS:

            subsets[f"confidence_{threshold}"] = (
                valid_confidence
                & (c >= threshold)
            )

        for label in np.unique(labels):

            subsets[f"label_{int(label)}"] = (
                valid_confidence
                & (c >= 0.3)
                & (labels == label)
            )

        for axis, (eye, head) in signals.items():

            for subset, mask in subsets.items():

                # Eye confidence follows the eye stream.
                # For label-specific analyses, both
                # endpoints must share the label.

                head_mask = np.isfinite(head)

                if subset.startswith("label_"):

                    label = int(
                        subset.split("_")[1]
                    )

                    head_mask &= labels == label

                r, counts = masked_cross_correlation(
                    eye,
                    head,
                    mask,
                    head_mask,
                    max_lag
                )

                if not np.isfinite(r).any():
                    continue

                best = np.nanargmax(r)
                zero = max_lag

                peak_r = r[best]
                zero_r = r[zero]

                results.append({
                    "archive": archive,
                    "participant": p,
                    "trial": tr,
                    "axis": axis,
                    "subset": subset,
                    "sampling_hz": sr,
                    "best_lag_samples": lags[best],
                    "best_lag_ms": lag_ms[best],
                    "peak_correlation": peak_r,
                    "zero_lag_correlation": zero_r,
                    "correlation_improvement":
                        peak_r - zero_r,
                    "peak_at_boundary":
                        abs(lags[best]) == max_lag,
                    "n_pairs_at_peak": counts[best],
                    "n_pairs_at_zero": counts[zero]
                })

                for k, ms, value, count in zip(
                    lags, lag_ms, r, counts
                ):

                    curves.append({
                        "archive": archive,
                        "participant": p,
                        "trial": tr,
                        "axis": axis,
                        "subset": subset,
                        "lag_samples": k,
                        "lag_ms": ms,
                        "correlation": value,
                        "n_pairs": count
                    })

df = pd.DataFrame(results)
cc = pd.DataFrame(curves)

df.to_csv(
    TABLES / "baseline_lag_estimates.csv",
    index=False
)

cc.to_csv(
    TABLES / "cross_correlation_curves.csv",
    index=False
)

summary = (
    df.groupby(["archive", "axis", "subset"])
    .agg(
        recordings=("best_lag_ms", "count"),
        mean_lag_ms=("best_lag_ms", "mean"),
        median_lag_ms=("best_lag_ms", "median"),
        sd_lag_ms=("best_lag_ms", "std"),
        median_peak_r=("peak_correlation", "median"),
        median_zero_r=(
            "zero_lag_correlation", "median"
        ),
        median_improvement=(
            "correlation_improvement", "median"
        ),
        boundary_peaks=("peak_at_boundary", "sum")
    )
    .reset_index()
)

summary.to_csv(
    TABLES / "baseline_lag_summary.csv",
    index=False
)

print("\n=== BASELINE LAG SUMMARY ===")
print(summary.to_string(index=False))

primary = df[
    df.subset == "confidence_0.3"
]

print("\n=== PRIMARY LAG DISTRIBUTIONS ===")

print(
    primary.groupby(["archive", "axis"])[
        "best_lag_ms"
    ].describe().to_string()
)

print("\n=== PEAK CORRELATION DISTRIBUTIONS ===")

print(
    primary.groupby(["archive", "axis"])[
        "peak_correlation"
    ].describe().to_string()
)

print("\n=== BOUNDARY PEAKS ===")

print(
    df.groupby(["archive", "axis", "subset"])[
        "peak_at_boundary"
    ].sum().to_string()
)

participant = (
    df.groupby([
        "archive", "participant", "axis", "subset"
    ])[
        ["best_lag_ms", "peak_correlation"]
    ].median().reset_index()
)

participant.to_csv(
    TABLES / "participant_baseline_lags.csv",
    index=False
)

# Figure 19: lag distributions

fig, ax = plt.subplots(figsize=(10, 6))

data = []
names = []

for archive in ARCHIVES:

    for axis in ["azimuth", "elevation"]:

        g = primary[
            (primary.archive == archive)
            & (primary.axis == axis)
        ]

        data.append(g.best_lag_ms.values)
        names.append(f"{archive}\n{axis}")

ax.boxplot(data)
ax.set_xticks(range(1, len(names)+1))
ax.set_xticklabels(names)
ax.axhline(0, linestyle="--", color="gray")
ax.set_ylabel("Estimated baseline lag (ms)")
ax.set_title("Baseline Eye–Head Lag Estimates")

plt.tight_layout()

plt.savefig(
    FIGURES / "19_baseline_lag_distributions.png",
    dpi=300
)

plt.close()

# Figure 20: median cross-correlation curves

for archive in ARCHIVES:

    for axis in ["azimuth", "elevation"]:

        plt.figure(figsize=(9, 5))

        for threshold in THRESHOLDS:

            g = cc[
                (cc.archive == archive)
                & (cc.axis == axis)
                & (
                    cc.subset
                    == f"confidence_{threshold}"
                )
            ]

            agg = g.groupby("lag_samples").agg(
                lag_ms=("lag_ms", "median"),
                median_r=("correlation", "median")
            )

            plt.plot(
                agg.lag_ms,
                agg.median_r,
                label=f"Confidence >= {threshold}"
            )

        plt.axvline(
            0, linestyle="--", color="gray"
        )

        plt.xlabel("Lag (ms)")
        plt.ylabel("Correlation: eye vs. negative head")
        plt.title(f"{archive}: {axis}")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURES /
            f"20_cross_correlation_{archive}_{axis}.png",
            dpi=300
        )

        plt.close()

# Figure 21: peak correlation improvement

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(
    primary.zero_lag_correlation,
    primary.peak_correlation,
    alpha=0.5
)

lims = [-0.2, 1]

ax.plot(
    lims, lims,
    linestyle="--", color="gray"
)

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("Zero-lag compensatory correlation")
ax.set_ylabel("Peak compensatory correlation")

plt.tight_layout()

plt.savefig(
    FIGURES / "21_peak_correlation_improvement.png",
    dpi=300
)

plt.close()

print("\nAll cross-correlation statistics saved.")
