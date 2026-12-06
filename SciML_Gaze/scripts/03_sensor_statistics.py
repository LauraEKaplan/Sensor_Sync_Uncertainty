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

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

recordings = []
signals = []
labels = []
comparisons = []
errors = []

SIGNALS = {
    "eye_speed": "ETG.EIH_vel",
    "eye_raw_speed": "ETG.EIH_rawvel",
    "eye_azimuth_velocity": "ETG.Az_Vel",
    "eye_elevation_velocity": "ETG.El_Vel",
    "head_speed": "IMU.Head_Vel",
    "head_azimuth_velocity": "IMU.Az_Vel",
    "head_elevation_velocity": "IMU.El_Vel",
    "gaze_speed": "GIW.GIW_Vel",
    "gaze_azimuth_velocity": "GIW.Az_Vel",
    "gaze_elevation_velocity": "GIW.El_Vel",
    "eye_confidence": "ETG.Confidence",
    "vergence": "ETG.Vergence",
    "pupil_radius_eye0": "ETG.pupil_radius_eye0",
    "pupil_radius_eye1": "ETG.pupil_radius_eye1"
}

def get_field(data, path):
    for key in path.split("."):
        data = data[key]
    return data

def scalar(data, key):
    try:
        return float(np.asarray(data[key]).squeeze())
    except (KeyError, TypeError, ValueError):
        return np.nan

def summarize(x):
    x = np.asarray(x, dtype=float).ravel()
    valid = x[np.isfinite(x)]

    result = {
        "n_values": len(x),
        "n_finite": len(valid),
        "n_nan": int(np.isnan(x).sum()),
        "n_inf": int(np.isinf(x).sum()),
        "nonfinite_pct": (
            100 * (1 - len(valid) / len(x))
            if len(x) else np.nan
        )
    }

    if len(valid):
        result.update({
            "mean": np.mean(valid),
            "std": np.std(valid),
            "median": np.median(valid),
            "min": np.min(valid),
            "max": np.max(valid),
            "p01": np.percentile(valid, 1),
            "p05": np.percentile(valid, 5),
            "p25": np.percentile(valid, 25),
            "p75": np.percentile(valid, 75),
            "p95": np.percentile(valid, 95),
            "p99": np.percentile(valid, 99),
            "rms": np.sqrt(np.mean(valid ** 2))
        })

    return result

# ==================================================
# PART 1: SENSOR STATISTICS
# ==================================================

for archive in ARCHIVES:

    files = sorted((ROOT / archive).rglob("*.mat"))

    for f in tqdm(files, desc=f"Analyzing {archive}"):

        try:
            d = loadmat(
                f, simplify_cells=True
            )["ProcessData"]

            p = int(d["PrIdx"])
            tr = int(d["TrIdx"])

            t = np.asarray(
                d["T"], dtype=float
            ).ravel()

            if len(t) < 2:
                raise ValueError("Insufficient timestamps")

            dt = np.diff(t)
            positive_dt = dt[
                np.isfinite(dt) & (dt > 0)
            ]

            median_dt = (
                np.median(positive_dt)
                if len(positive_dt) else np.nan
            )

            confidence = np.asarray(
                d["ETG"]["Confidence"], dtype=float
            ).ravel()

            y = np.asarray(
                d["ETG"]["Labels"]
            ).ravel()

            valid_conf = np.isfinite(confidence)

            low_conf = (
                valid_conf & (confidence < 0.3)
            )

            recordings.append({
                "archive": archive,
                "filename": f.name,
                "participant": p,
                "trial": tr,
                "n_samples": len(t),
                "duration_sec": t[-1] - t[0],
                "duration_min": (t[-1] - t[0]) / 60,
                "nominal_sr": scalar(d, "SR"),
                "effective_sr": 1 / median_dt,
                "median_dt_sec": median_dt,
                "min_dt_sec": np.nanmin(dt),
                "max_dt_sec": np.nanmax(dt),
                "duplicate_timestamps": int(
                    np.sum(dt == 0)
                ),
                "nonmonotonic_timestamps": int(
                    np.sum(dt < 0)
                ),
                "nonfinite_timestamps": int(
                    np.sum(~np.isfinite(t))
                ),
                "large_timestamp_gaps": int(
                    np.sum(dt > 1.5 * median_dt)
                ),
                "confidence_mean": (
                    np.mean(confidence[valid_conf])
                    if valid_conf.any() else np.nan
                ),
                "confidence_missing_pct": (
                    100 * np.mean(~valid_conf)
                ),
                "low_confidence_pct": (
                    100 * low_conf.sum() / valid_conf.sum()
                    if valid_conf.any() else np.nan
                ),
                "nonzero_label_pct": (
                    100 * np.mean(y != 0)
                ),
                "label_length_matches": len(y) == len(t),
                "confidence_length_matches": (
                    len(confidence) == len(t)
                ),
                "ETG_toff": scalar(d, "ETG_toff"),
                "ZED_toff": scalar(d, "ZED_toff"),
                "HeadDrift_deg": scalar(
                    d, "HeadDrift_deg"
                ),
                "HeadDrift_deg_cor": scalar(
                    d, "HeadDrift_deg_cor"
                ),
                "HeadDrift_rate": scalar(
                    d, "HeadDrift_rate"
                ),
                "HeadDrift_rate_cor": scalar(
                    d, "HeadDrift_rate_cor"
                ),
                "DepthPresent": scalar(
                    d, "DepthPresent"
                )
            })

            for name, path in SIGNALS.items():

                try:
                    x = get_field(d, path)

                    signals.append({
                        "archive": archive,
                        "participant": p,
                        "trial": tr,
                        "signal": name,
                        "length_matches_t": (
                            np.size(x) == len(t)
                        ),
                        **summarize(x)
                    })

                except Exception as e:
                    errors.append({
                        "archive": archive,
                        "filename": f.name,
                        "field": path,
                        "error": str(e)
                    })

            values, counts = np.unique(
                y, return_counts=True
            )

            for value, count in zip(values, counts):
                labels.append({
                    "archive": archive,
                    "participant": p,
                    "trial": tr,
                    "label": int(value),
                    "n_samples": int(count)
                })

            del d

        except Exception as e:
            errors.append({
                "archive": archive,
                "filename": f.name,
                "field": "recording",
                "error": str(e)
            })

rec = pd.DataFrame(recordings)
sig = pd.DataFrame(signals)
lab = pd.DataFrame(labels)

rec.to_csv(
    TABLES / "sensor_recording_statistics.csv",
    index=False
)

sig.to_csv(
    TABLES / "sensor_signal_statistics.csv",
    index=False
)

lab.to_csv(
    TABLES / "processed_label_counts.csv",
    index=False
)

# ==================================================
# PART 2: COMPARE BOTH DATASET VERSIONS
# ==================================================

files_a = {
    f.name: f
    for f in (ROOT / ARCHIVES[0]).rglob("*.mat")
}

files_b = {
    f.name: f
    for f in (ROOT / ARCHIVES[1]).rglob("*.mat")
}

compare_fields = list(SIGNALS.values()) + [
    "T",
    "ETG.Labels",
    "ETG.EIHvector",
    "ETG.EIHvector_raw",
    "IMU.HeadVector",
    "IMU.HeadPose",
    "IMU.HeadPose_cor",
    "GIW.GIWvector",
    "ZED.PosData",
    "ZED.RotData",
    "ZED.FrameNo"
]

for filename in tqdm(
    sorted(set(files_a) & set(files_b)),
    desc="Comparing dataset versions"
):

    try:
        a = loadmat(
            files_a[filename],
            simplify_cells=True
        )["ProcessData"]

        b = loadmat(
            files_b[filename],
            simplify_cells=True
        )["ProcessData"]

        for field in compare_fields:

            try:
                x = np.asarray(
                    get_field(a, field), dtype=float
                )

                y = np.asarray(
                    get_field(b, field), dtype=float
                )

                if x.shape != y.shape:
                    comparisons.append({
                        "filename": filename,
                        "field": field,
                        "shape_match": False
                    })
                    continue

                same = (
                    (x == y)
                    | (np.isnan(x) & np.isnan(y))
                )

                valid = (
                    np.isfinite(x) & np.isfinite(y)
                )

                diff = x[valid] - y[valid]

                comparisons.append({
                    "filename": filename,
                    "participant": int(a["PrIdx"]),
                    "trial": int(a["TrIdx"]),
                    "field": field,
                    "shape_match": True,
                    "n_values": x.size,
                    "n_changed": int(np.sum(~same)),
                    "changed_pct": (
                        100 * np.mean(~same)
                    ),
                    "mean_abs_difference": (
                        np.mean(np.abs(diff))
                        if len(diff) else np.nan
                    ),
                    "rmse_difference": (
                        np.sqrt(np.mean(diff ** 2))
                        if len(diff) else np.nan
                    ),
                    "max_abs_difference": (
                        np.max(np.abs(diff))
                        if len(diff) else np.nan
                    )
                })

            except Exception as e:
                errors.append({
                    "archive": "comparison",
                    "filename": filename,
                    "field": field,
                    "error": str(e)
                })

        del a, b

    except Exception as e:
        errors.append({
            "archive": "comparison",
            "filename": filename,
            "field": "recording",
            "error": str(e)
        })

cmp = pd.DataFrame(comparisons)

cmp.to_csv(
    TABLES / "sensor_version_comparison.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["archive", "filename", "field", "error"]
).to_csv(
    TABLES / "sensor_processing_errors.csv",
    index=False
)

# ==================================================
# PART 3: SUMMARY STATISTICS
# ==================================================

for archive in ARCHIVES:

    r = rec[rec.archive == archive]
    s = sig[sig.archive == archive]
    l = lab[lab.archive == archive]

    print("\n" + "=" * 65)
    print("ARCHIVE:", archive)
    print("=" * 65)

    print("Recordings:", len(r))
    print("Participants:", r.participant.nunique())
    print("Total samples:", r.n_samples.sum())
    print("Total duration (hours):",
          r.duration_sec.sum() / 3600)

    for col in [
        "duration_sec",
        "effective_sr",
        "confidence_mean",
        "confidence_missing_pct",
        "low_confidence_pct",
        "nonzero_label_pct",
        "ETG_toff",
        "ZED_toff",
        "HeadDrift_deg",
        "HeadDrift_deg_cor"
    ]:
        print("\n", col)
        print(r[col].describe())

    print("\nTIMESTAMP QUALITY")

    for col in [
        "duplicate_timestamps",
        "nonmonotonic_timestamps",
        "nonfinite_timestamps",
        "large_timestamp_gaps"
    ]:
        print(col, ":", r[col].sum())

    print("\nSIGNAL QUALITY")

    print(
        s.groupby("signal")[
            ["n_values", "n_nan", "n_inf"]
        ].sum().to_string()
    )

    print("\nVELOCITY AND SIGNAL STATISTICS")

    print(
        s.groupby("signal")[
            ["mean", "median", "p95", "p99"]
        ].median().to_string()
    )

    print("\nPROCESSED LABEL DISTRIBUTION")

    counts = l.groupby("label").n_samples.sum()

    print(pd.DataFrame({
        "n_samples": counts,
        "percentage": 100 * counts / counts.sum()
    }))

print("\n=== VERSION COMPARISON ===")

print(
    cmp.groupby("field")[
        ["changed_pct", "mean_abs_difference"]
    ].median().to_string()
)

print("\nProcessing errors:", len(errors))

# ==================================================
# PART 4: FIGURES
# ==================================================

def archive_boxplot(column, ylabel, filename):

    data = [
        rec.loc[
            rec.archive == a, column
        ].dropna().values
        for a in ARCHIVES
    ]

    plt.figure(figsize=(8, 5))
    plt.boxplot(data)
    plt.xticks([1, 2], ARCHIVES)
    plt.ylabel(ylabel)
    plt.xlabel("Dataset archive")
    plt.tight_layout()
    plt.savefig(
        FIGURES / filename, dpi=300
    )
    plt.close()

archive_boxplot(
    "duration_min",
    "Recording duration (minutes)",
    "05_sensor_recording_durations.png"
)

archive_boxplot(
    "effective_sr",
    "Effective sampling frequency (Hz)",
    "06_sensor_sampling_frequency.png"
)

archive_boxplot(
    "confidence_mean",
    "Mean eye-tracking confidence",
    "07_eye_confidence.png"
)

archive_boxplot(
    "low_confidence_pct",
    "Low-confidence samples (%)",
    "08_low_confidence_samples.png"
)

archive_boxplot(
    "ETG_toff",
    "Stored ETG offset (native units)",
    "09_etg_offsets.png"
)

archive_boxplot(
    "ZED_toff",
    "Stored ZED offset (native units)",
    "10_zed_offsets.png"
)

archive_boxplot(
    "HeadDrift_deg",
    "Head drift (degrees)",
    "11_head_drift.png"
)

archive_boxplot(
    "HeadDrift_deg_cor",
    "Corrected head drift (degrees)",
    "12_corrected_head_drift.png"
)

summary = cmp.groupby("field").changed_pct.median()

summary.sort_values().plot(
    kind="barh", figsize=(10, 9)
)

plt.xlabel("Median changed values (%)")
plt.title("Numerical Differences Between Dataset Versions")
plt.tight_layout()
plt.savefig(
    FIGURES / "13_dataset_version_comparison.png",
    dpi=300
)
plt.close()

print("\nAll sensor tables and figures saved.")
