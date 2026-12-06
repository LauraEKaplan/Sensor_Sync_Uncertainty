from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw/LabelData")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

recordings = []
label_counts = []
events = []

files = sorted(ROOT.rglob("*.mat"))

for f in files:

    d = loadmat(f, simplify_cells=True)["LabelData"]

    participant = int(d["PrIdx"])
    trial = int(d["TrIdx"])
    labeller = int(d["LbrIdx"])

    t = np.asarray(d["T"], dtype=float).ravel()
    y = np.asarray(d["Labels"]).ravel()

    if len(t) != len(y) or len(t) < 2:
        raise ValueError(f"Invalid sample dimensions: {f}")

    dt = np.diff(t)
    median_dt = np.median(dt)

    if not np.all(np.isfinite(t)) or np.any(dt <= 0):
        raise ValueError(f"Invalid timestamps: {f}")

    duration = t[-1] - t[0]

    recordings.append({
        "filename": f.name,
        "participant": participant,
        "trial": trial,
        "labeller": labeller,
        "n_samples": len(t),
        "duration_sec": duration,
        "duration_min": duration / 60,
        "median_dt_sec": median_dt,
        "sampling_hz": 1 / median_dt,
        "min_dt_sec": dt.min(),
        "max_dt_sec": dt.max(),
        "duplicate_timestamps": int(np.sum(dt == 0)),
        "nonmonotonic_timestamps": int(np.sum(dt < 0)),
        "zero_label_samples": int(np.sum(y == 0)),
        "nonzero_label_samples": int(np.sum(y != 0)),
        "per_complete_reported": float(d["perComplete"]),
        "per_complete_calculated": 100 * np.mean(y != 0)
    })

    # Sample-level label counts
    values, counts = np.unique(y, return_counts=True)

    for value, count in zip(values, counts):
        label_counts.append({
            "filename": f.name,
            "participant": participant,
            "trial": trial,
            "labeller": labeller,
            "label": int(value),
            "n_samples": int(count),
            "percentage": 100 * count / len(y)
        })

    # Reconstruct contiguous label segments directly
    # from sample-level labels to avoid uint16 issues.
    boundaries = np.flatnonzero(y[1:] != y[:-1]) + 1

    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(y)]

    for start, end in zip(starts, ends):

        label = int(y[start])

        events.append({
            "filename": f.name,
            "participant": participant,
            "trial": trial,
            "labeller": labeller,
            "label": label,
            "start_index": int(start),
            "end_index": int(end - 1),
            "start_sec": t[start],
            "end_sec": t[end - 1],
            "n_samples": int(end - start),
            "duration_sec": (
                t[end] - t[start]
                if end < len(t)
                else t[-1] + median_dt - t[start]
            )
        })

rec = pd.DataFrame(recordings)
labels = pd.DataFrame(label_counts)
evt = pd.DataFrame(events)

rec.to_csv(
    TABLES / "annotation_statistics.csv", index=False
)

labels.to_csv(
    TABLES / "label_sample_counts.csv", index=False
)

evt.to_csv(
    TABLES / "label_segments.csv", index=False
)

# Unique participant-trial recordings
unique_rec = rec.drop_duplicates(
    ["participant", "trial"]
)

unique_rec.to_csv(
    TABLES / "unique_recording_statistics.csv",
    index=False
)

sample_summary = labels.groupby("label").agg(
    n_samples=("n_samples", "sum")
)

sample_summary["percentage"] = (
    100 * sample_summary["n_samples"]
    / sample_summary["n_samples"].sum()
)

segment_summary = evt.groupby("label").agg(
    n_segments=("duration_sec", "size"),
    mean_duration_sec=("duration_sec", "mean"),
    median_duration_sec=("duration_sec", "median"),
    std_duration_sec=("duration_sec", "std"),
    min_duration_sec=("duration_sec", "min"),
    max_duration_sec=("duration_sec", "max")
)

sample_summary.to_csv(
    TABLES / "label_distribution_all_annotations.csv"
)

segment_summary.to_csv(
    TABLES / "segment_duration_statistics.csv"
)

print("\n=== DATASET COMPOSITION ===")
print("Annotation files:", len(rec))
print("Participants:", rec.participant.nunique())
print("Unique recordings:", len(unique_rec))
print("Annotators:", rec.labeller.nunique())

print("\n=== RECORDING STATISTICS ===")
print("Unique recording samples:",
      unique_rec.n_samples.sum())
print("Unique recording duration (minutes):",
      unique_rec.duration_min.sum())
print("Unique recording duration (hours):",
      unique_rec.duration_sec.sum() / 3600)

print("\nRecording duration (seconds):")
print(unique_rec.duration_sec.describe())

print("\n=== ANNOTATION STATISTICS ===")
print("Total annotation samples:",
      rec.n_samples.sum())
print("Total nonzero label samples:",
      rec.nonzero_label_samples.sum())

print("\nAnnotation completeness (%):")
print(rec.per_complete_calculated.describe())

print("\nSampling frequency (Hz):")
print(rec.sampling_hz.describe())

print("\nMaximum completeness discrepancy:")
print(
    (
        rec.per_complete_reported
        - rec.per_complete_calculated
    ).abs().max()
)

print("\n=== LABEL DISTRIBUTION ===")
print(sample_summary)

print("\n=== SEGMENT STATISTICS ===")
print(segment_summary)

print("\n=== TIMESTAMP QUALITY ===")
print("Duplicate timestamps:",
      rec.duplicate_timestamps.sum())
print("Nonmonotonic timestamps:",
      rec.nonmonotonic_timestamps.sum())

# FIGURE 1: Recordings per participant
unique_rec.groupby("participant").size().plot(
    kind="bar", figsize=(10, 5)
)
plt.xlabel("Participant ID")
plt.ylabel("Unique recordings")
plt.title("Recordings per Participant")
plt.tight_layout()
plt.savefig(
    FIGURES / "01_recordings_per_participant.png",
    dpi=300
)
plt.close()

# FIGURE 2: Annotation completeness
plt.figure(figsize=(8, 5))
plt.hist(
    rec.per_complete_calculated,
    bins=15,
    edgecolor="black"
)
plt.xlabel("Annotation completeness (%)")
plt.ylabel("Annotation files")
plt.title("Annotation Completeness Distribution")
plt.tight_layout()
plt.savefig(
    FIGURES / "02_annotation_completeness.png",
    dpi=300
)
plt.close()

# FIGURE 3: Label distribution
sample_summary.n_samples.plot(
    kind="bar", figsize=(8, 5)
)
plt.xlabel("Label ID")
plt.ylabel("Annotation samples")
plt.title("Sample-Level Label Distribution")
plt.tight_layout()
plt.savefig(
    FIGURES / "03_label_distribution.png",
    dpi=300
)
plt.close()

# FIGURE 4: Recording durations
plt.figure(figsize=(8, 5))
plt.hist(
    unique_rec.duration_min,
    bins=15,
    edgecolor="black"
)
plt.xlabel("Recording duration (minutes)")
plt.ylabel("Unique recordings")
plt.title("Recording Duration Distribution")
plt.tight_layout()
plt.savefig(
    FIGURES / "04_recording_durations.png",
    dpi=300
)
plt.close()

print("\nAll tables and figures saved.")
