from pathlib import Path
from scipy.io import loadmat
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

ARCHIVES = ["11673645", "11673717"]

THRESHOLDS = [0.0, 0.3, 0.5, 0.7, 0.9]

quality_rows = []
velocity_rows = []
threshold_rows = []

def stats(x):

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "p95_abs": np.nan,
            "p99_abs": np.nan,
            "max_abs": np.nan
        }

    return {
        "n": len(x),
        "mean": np.mean(x),
        "std": np.std(x),
        "median": np.median(x),
        "p95_abs": np.percentile(np.abs(x), 95),
        "p99_abs": np.percentile(np.abs(x), 99),
        "max_abs": np.max(np.abs(x))
    }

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

        c = np.asarray(
            d["ETG"]["Confidence"],
            dtype=float
        ).ravel()

        y = np.asarray(
            d["ETG"]["Labels"]
        ).ravel()

        signals = {
            "eye_speed": np.asarray(
                d["ETG"]["EIH_vel"]
            ).ravel(),
            "eye_az": np.asarray(
                d["ETG"]["Az_Vel"]
            ).ravel(),
            "eye_el": np.asarray(
                d["ETG"]["El_Vel"]
            ).ravel(),
            "head_speed": np.asarray(
                d["IMU"]["Head_Vel"]
            ).ravel(),
            "head_az": np.asarray(
                d["IMU"]["Az_Vel"]
            ).ravel(),
            "head_el": np.asarray(
                d["IMU"]["El_Vel"]
            ).ravel(),
            "gaze_speed": np.asarray(
                d["GIW"]["GIW_Vel"]
            ).ravel()
        }

        n = len(t)

        eye_finite = (
            np.isfinite(signals["eye_az"])
            & np.isfinite(signals["eye_el"])
        )

        head_finite = (
            np.isfinite(signals["head_az"])
            & np.isfinite(signals["head_el"])
        )

        confidence_finite = np.isfinite(c)

        paired_finite = eye_finite & head_finite

        valid = (
            paired_finite
            & confidence_finite
            & (c >= 0.3) & (c <= 1)
        )

        valid_labelled = valid & (y != 0)

        quality_rows.append({
            "archive": archive,
            "participant": p,
            "trial": tr,
            "total_samples": n,
            "finite_eye_samples": eye_finite.sum(),
            "finite_head_samples": head_finite.sum(),
            "finite_paired_samples": paired_finite.sum(),
            "finite_confidence_samples":
                confidence_finite.sum(),
            "confidence_outside_0_1": (
                confidence_finite
                & ((c < 0) | (c > 1))
            ).sum(),
            "confidence_pass_samples": (
                confidence_finite & (c >= 0.3) & (c <= 1)
            ).sum(),
            "valid_samples": valid.sum(),
            "valid_pct": 100 * valid.mean(),
            "valid_labelled_samples":
                valid_labelled.sum(),
            "valid_labelled_pct":
                100 * valid_labelled.mean(),
            "valid_sample_minutes":
                valid.sum() * dt / 60
        })

        for threshold in THRESHOLDS:

            mask = (
                paired_finite
                & confidence_finite
                & (c >= threshold) & (c <= 1)
            )

            threshold_rows.append({
                "archive": archive,
                "participant": p,
                "trial": tr,
                "threshold": threshold,
                "total_samples": n,
                "retained_samples": mask.sum(),
                "retained_pct": 100 * mask.mean()
            })

        for name, x in signals.items():

            for subset, mask in [
                ("all", np.ones(n, dtype=bool)),
                ("confidence_filtered", valid),
                ("filtered_nonzero_labels",
                 valid_labelled)
            ]:

                velocity_rows.append({
                    "archive": archive,
                    "participant": p,
                    "trial": tr,
                    "signal": name,
                    "subset": subset,
                    **stats(x[mask])
                })

q = pd.DataFrame(quality_rows)
v = pd.DataFrame(velocity_rows)
h = pd.DataFrame(threshold_rows)

q.to_csv(
    TABLES / "sensor_quality_filtered.csv",
    index=False
)

v.to_csv(
    TABLES / "velocity_statistics_filtered.csv",
    index=False
)

h.to_csv(
    TABLES / "confidence_threshold_sensitivity.csv",
    index=False
)

print("\n=== SENSOR QUALITY ===")

for archive, g in q.groupby("archive"):

    print("\nARCHIVE:", archive)

    total = g.total_samples.sum()

    print("Total samples:", total)
    print("Finite eye samples:",
          g.finite_eye_samples.sum())
    print("Finite head samples:",
          g.finite_head_samples.sum())
    print("Finite paired samples:",
          g.finite_paired_samples.sum())

    print("Confidence outside [0,1]:",
          g.confidence_outside_0_1.sum())

    print("Valid samples:",
          g.valid_samples.sum())

    print("Pooled valid percentage:",
          100 * g.valid_samples.sum() / total)

    print("Valid nonzero-label samples:",
          g.valid_labelled_samples.sum())

    print("Valid sample duration (minutes):",
          g.valid_sample_minutes.sum())

    print("\nRecording-level valid percentage:")
    print(g.valid_pct.describe())

    print("\nLowest quality recordings:")

    print(
        g.nsmallest(10, "valid_pct")[
            ["participant", "trial", "valid_pct"]
        ].to_string(index=False)
    )

print("\n=== CONFIDENCE THRESHOLD SENSITIVITY ===")

pooled = (
    h.groupby(["archive", "threshold"])[
        ["total_samples", "retained_samples"]
    ].sum().reset_index()
)

pooled["retained_pct"] = (
    100 * pooled.retained_samples
    / pooled.total_samples
)

print(pooled.to_string(index=False))

pooled.to_csv(
    TABLES / "confidence_threshold_summary.csv",
    index=False
)

print("\n=== FILTERED VELOCITY STATISTICS ===")

print(
    v.groupby(["archive", "signal", "subset"])[
        ["median", "p95_abs", "p99_abs"]
    ].median().to_string()
)

# Figure 15: usable data by recording

plt.figure(figsize=(8, 5))

plt.boxplot([
    q.loc[q.archive == a, "valid_pct"].values
    for a in ARCHIVES
])

plt.xticks([1, 2], ARCHIVES)
plt.ylabel("Valid samples (%)")
plt.title("Confidence-Filtered Sensor Quality")
plt.tight_layout()

plt.savefig(
    FIGURES / "15_filtered_sensor_quality.png",
    dpi=300
)

plt.close()

# Figure 16: confidence threshold sensitivity

plt.figure(figsize=(8, 5))

for archive, g in pooled.groupby("archive"):

    plt.plot(
        g.threshold,
        g.retained_pct,
        marker="o",
        label=archive
    )

plt.axvline(0.3, linestyle="--", color="gray")
plt.xlabel("Confidence threshold")
plt.ylabel("Retained samples (%)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "16_confidence_threshold_sensitivity.png",
    dpi=300
)

plt.close()

print("\nAll quality statistics saved.")
