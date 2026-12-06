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

OFFSETS_MS = [
    -200, -150, -100, -75, -50, -25,
    0,
    25, 50, 75, 100, 150, 200
]

MAX_LAG_MS = 500
MIN_SAMPLES = 300

rows = []

def shift_signal(x, k):

    out = np.full(len(x), np.nan)

    if k == 0:
        return x.copy()

    if k > 0:
        out[k:] = x[:-k]
    else:
        out[:k] = x[-k:]

    return out


def lag_curve(eye, head, mask, max_lag):

    # Estimate correlation between eye velocity
    # and negative head velocity.

    mx = (
        mask & np.isfinite(eye)
    ).astype(float)

    my = np.isfinite(head).astype(float)

    x = np.where(mx > 0, eye, 0.0)
    y = np.where(my > 0, -head, 0.0)

    def corr(a, b):

        full = correlate(
            a, b,
            mode="full",
            method="fft"
        )

        center = len(b) - 1

        return full[
            center-max_lag:
            center+max_lag+1
        ]

    n = np.rint(corr(mx, my))

    sx = corr(x, my)
    sy = corr(mx, y)

    sxx = corr(x*x, my)
    syy = corr(mx, y*y)

    sxy = corr(x, y)

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        cov = sxy - sx*sy/n

        vx = sxx - sx*sx/n
        vy = syy - sy*sy/n

        denom = np.sqrt(
            np.maximum(vx, 0)
            * np.maximum(vy, 0)
        )

        r = cov / denom

    r[
        (n < MIN_SAMPLES)
        | (denom <= 0)
        | ~np.isfinite(r)
    ] = np.nan

    r = np.clip(r, -1, 1)

    return (
        np.arange(-max_lag, max_lag+1),
        r,
        n
    )


def estimate(eye, head, mask, max_lag):

    lags, r, counts = lag_curve(
        eye, head, mask, max_lag
    )

    if not np.isfinite(r).any():
        return None

    i = np.nanargmax(r)

    peak = r[i]

    # Width of the contiguous near-peak region.
    # This is an ambiguity diagnostic, not a CI.

    left = i
    right = i

    while (
        left > 0
        and np.isfinite(r[left-1])
        and r[left-1] >= peak-0.01
    ):
        left -= 1

    while (
        right < len(r)-1
        and np.isfinite(r[right+1])
        and r[right+1] >= peak-0.01
    ):
        right += 1

    return {
        "lag_samples": int(lags[i]),
        "peak_r": float(peak),
        "zero_r": float(r[max_lag]),
        "peak_width_samples": right-left,
        "boundary": i in [0, len(r)-1],
        "n_pairs": int(counts[i])
    }


# Validate lag sign using an exactly known shift.

rng = np.random.default_rng(42)

test_head = rng.normal(size=10000)
test_eye = -test_head

test_mask = np.ones(
    len(test_eye), dtype=bool
)

for k in [-30, 0, 30]:

    test = estimate(
        test_eye,
        shift_signal(test_head, k),
        test_mask,
        100
    )

    assert test["lag_samples"] == -k, test

print("Synthetic lag sign test passed.")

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

        max_lag = int(
            round(MAX_LAG_MS / (dt*1000))
        )

        offsets = {
            ms: int(round(ms/(dt*1000)))
            for ms in OFFSETS_MS
        }

        # Fixed interior support prevents artificial
        # edge effects from changing the sample set.

        margin = (
            max_lag
            + max(abs(k) for k in offsets.values())
        )

        interior = np.zeros(
            len(t), dtype=bool
        )

        interior[margin:-margin] = True

        c = np.asarray(
            d["ETG"]["Confidence"]
        ).ravel()

        signals = {
            "azimuth": (
                d["ETG"]["Az_Vel"],
                d["IMU"]["Az_Vel"]
            ),
            "elevation": (
                d["ETG"]["El_Vel"],
                d["IMU"]["El_Vel"]
            )
        }

        for axis, (eye, head) in signals.items():

            eye = np.asarray(
                eye, dtype=float
            ).ravel()

            head = np.asarray(
                head, dtype=float
            ).ravel()

            for threshold in THRESHOLDS:

                mask = (
                    interior
                    & np.isfinite(c)
                    & (c >= threshold)
                    & (c <= 1)
                    & np.isfinite(eye)
                )

                baseline = estimate(
                    eye, head, mask, max_lag
                )

                if baseline is None:
                    continue

                for requested_ms, k in offsets.items():

                    shifted = shift_signal(head, k)

                    result = estimate(
                        eye,
                        shifted,
                        mask,
                        max_lag
                    )

                    if result is None:
                        continue

                    # A positive injected head delay
                    # produces a negative estimated lag.

                    actual_ms = k*dt*1000

                    absolute_estimate = (
                        -result["lag_samples"]
                        * dt*1000
                    )

                    adjusted_estimate = (
                        baseline["lag_samples"]
                        - result["lag_samples"]
                    ) * dt*1000

                    rows.append({
                        "archive": archive,
                        "participant": p,
                        "trial": tr,
                        "axis": axis,
                        "confidence_threshold":
                            threshold,
                        "requested_offset_ms":
                            requested_ms,
                        "actual_offset_ms":
                            actual_ms,
                        "baseline_lag_ms":
                            baseline["lag_samples"]
                            * dt*1000,
                        "estimated_offset_ms":
                            absolute_estimate,
                        "adjusted_offset_ms":
                            adjusted_estimate,
                        "absolute_error_ms":
                            absolute_estimate
                            - actual_ms,
                        "adjusted_error_ms":
                            adjusted_estimate
                            - actual_ms,
                        "peak_r":
                            result["peak_r"],
                        "peak_width_ms":
                            result["peak_width_samples"]
                            * dt*1000,
                        "boundary_peak":
                            result["boundary"],
                        "baseline_boundary":
                            baseline["boundary"],
                        "n_pairs":
                            result["n_pairs"]
                    })

df = pd.DataFrame(rows)

df.to_csv(
    TABLES / "synthetic_offset_recovery.csv",
    index=False
)

# Exclude zero injection from primary recovery
# metrics because adjusted recovery is trivially
# exact at zero.

evaluation = df[
    df.requested_offset_ms != 0
].copy()

def summarize(group):

    a = group.absolute_error_ms.to_numpy()
    b = group.adjusted_error_ms.to_numpy()

    return pd.Series({
        "experiments": len(group),
        "absolute_mae_ms":
            np.mean(np.abs(a)),
        "absolute_rmse_ms":
            np.sqrt(np.mean(a*a)),
        "absolute_bias_ms":
            np.mean(a),
        "adjusted_mae_ms":
            np.mean(np.abs(b)),
        "adjusted_rmse_ms":
            np.sqrt(np.mean(b*b)),
        "adjusted_bias_ms":
            np.mean(b),
        "absolute_within_10ms_pct":
            100*np.mean(np.abs(a) <= 10),
        "adjusted_within_10ms_pct":
            100*np.mean(np.abs(b) <= 10),
        "median_peak_r":
            group.peak_r.median(),
        "median_peak_width_ms":
            group.peak_width_ms.median(),
        "boundary_peaks":
            group.boundary_peak.sum()
    })

keys = [
    "archive",
    "axis",
    "confidence_threshold"
]

summary = (
    evaluation.groupby(keys)
    .apply(summarize, include_groups=False)
    .reset_index()
)

summary.to_csv(
    TABLES / "synthetic_offset_summary.csv",
    index=False
)

by_offset = (
    evaluation.groupby(
        keys + ["requested_offset_ms"]
    )
    .apply(summarize, include_groups=False)
    .reset_index()
)

by_offset.to_csv(
    TABLES / "synthetic_offset_by_magnitude.csv",
    index=False
)

by_participant = (
    evaluation.groupby(
        keys + ["participant"]
    )
    .apply(summarize, include_groups=False)
    .reset_index()
)

by_participant.to_csv(
    TABLES / "participant_offset_recovery.csv",
    index=False
)

print("\n=== EXPERIMENT VALIDATION ===")
print("Total experiments:", len(df))
print("Expected experiments:", 14144)
print("Nonzero-offset experiments:", len(evaluation))
print("Boundary peaks:", df.boundary_peak.sum())

print("\n=== OFFSET RECOVERY SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== OFFSET MAGNITUDE SENSITIVITY ===")

print(
    by_offset[
        (by_offset.archive == "11673717")
        & (by_offset.confidence_threshold == 0.3)
    ].to_string(index=False)
)

# Recovery scatter plots.

for archive in ARCHIVES:

    for axis in ["azimuth", "elevation"]:

        g = df[
            (df.archive == archive)
            & (df.axis == axis)
            & (df.confidence_threshold == 0.3)
        ]

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.scatter(
            g.actual_offset_ms,
            g.estimated_offset_ms,
            alpha=0.15,
            s=8,
            label="Absolute recovery"
        )

        ax.scatter(
            g.actual_offset_ms,
            g.adjusted_offset_ms,
            alpha=0.15,
            s=8,
            label="Baseline-adjusted recovery"
        )

        ax.plot(
            [-200, 200],
            [-200, 200],
            "--",
            color="black",
            label="Perfect recovery"
        )

        ax.set_xlabel("Injected offset (ms)")
        ax.set_ylabel("Recovered offset (ms)")
        ax.set_title(f"{archive}: {axis}")
        ax.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES /
            f"24_offset_recovery_{archive}_{axis}.png",
            dpi=300
        )

        plt.close()

# Error versus confidence.

for archive in ARCHIVES:

    fig, ax = plt.subplots(figsize=(9, 5))

    for axis in ["azimuth", "elevation"]:

        g = summary[
            (summary.archive == archive)
            & (summary.axis == axis)
        ].sort_values("confidence_threshold")

        for metric in [
            "absolute_mae_ms",
            "adjusted_mae_ms"
        ]:

            ax.plot(
                g.confidence_threshold,
                g[metric],
                marker="o",
                label=f"{axis}: {metric}"
            )

    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Mean absolute error (ms)")
    ax.legend()
    ax.set_title(f"Offset Recovery Error: {archive}")

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        f"25_offset_error_{archive}.png",
        dpi=300
    )

    plt.close()

print("\nAll synthetic offset statistics saved.")
