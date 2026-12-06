from pathlib import Path
import numpy as np
import pandas as pd

TABLES = Path("results/tables")
OUT = Path("results/consolidated")
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "11673717"
ARCHIVES = ["11673645", "11673717"]

def read(name):
    d = pd.read_csv(TABLES / name)
    if "archive" in d.columns:
        d["archive"] = d["archive"].astype(str)
    return d

inventory = read("sensor_file_inventory.csv")
recordings = read("sensor_recording_statistics.csv")
annotations = read("annotation_statistics.csv")
unique_annotations = read("unique_recording_statistics.csv")
alignment = read("annotation_sensor_alignment.csv")
agreement = read("inter_annotator_agreement.csv")
recording_agreement = read("recording_level_agreement.csv")
quality = read("sensor_quality_filtered.csv")
confidence = read("confidence_threshold_summary.csv")
correlation = read("eye_head_correlation_summary.csv")
lags = read("baseline_lag_summary.csv")
vor = read("vor_gain_summary.csv")
improvement = read("vor_alignment_improvement.csv")
offsets = read("synthetic_offset_summary.csv")
experiments = read("synthetic_offset_recovery.csv")
errors = read("sensor_processing_errors.csv")

# ==================================================
# 1. VALIDATION
# ==================================================

expected = {
    "sensor_file_inventory.csv": 136,
    "sensor_recording_statistics.csv": 136,
    "sensor_signal_statistics.csv": 1904,
    "sensor_version_comparison.csv": 1700,
    "annotation_statistics.csv": 50,
    "annotation_sensor_alignment.csv": 50,
    "unique_recording_statistics.csv": 37,
    "inter_annotator_agreement.csv": 25,
    "baseline_lag_estimates.csv": 1900,
    "cross_correlation_curves.csv": 343900,
    "vor_gain_residual_statistics.csv": 11400,
    "synthetic_offset_recovery.csv": 14144,
    "sensor_processing_errors.csv": 0
}

validation = []

for filename, expected_rows in expected.items():

    observed = len(read(filename))

    validation.append({
        "filename": filename,
        "expected_rows": expected_rows,
        "observed_rows": observed,
        "passed": observed == expected_rows
    })

validation = pd.DataFrame(validation)

validation.to_csv(
    OUT / "01_validation.csv",
    index=False
)

print("\n=== CONSOLIDATION VALIDATION ===")
print(validation.to_string(index=False))

assert validation.passed.all(), \
    "Unexpected table dimensions"

assert not experiments.duplicated([
    "archive", "participant", "trial",
    "axis", "confidence_threshold",
    "requested_offset_ms"
]).any()

assert alignment.exact_timestamp_match.all()
assert len(errors) == 0

# ==================================================
# 2. DATASET COMPOSITION
# ==================================================

r = recordings[recordings.archive == PRIMARY]
i = inventory[inventory.archive == PRIMARY]
q = quality[quality.archive == PRIMARY]

dataset = pd.DataFrame([
    ("Sensor participants", r.participant.nunique()),
    ("Sensor recordings", len(r)),
    ("Sensor samples", r.n_samples.sum()),
    ("Sensor duration (minutes)", r.duration_min.sum()),
    ("Sensor duration (hours)", r.duration_min.sum()/60),
    ("Mean recording duration (sec)", r.duration_sec.mean()),
    ("Median recording duration (sec)", r.duration_sec.median()),
    ("Mean effective sampling frequency", r.effective_sr.mean()),
    ("Annotation files", len(annotations)),
    ("Annotated participants", annotations.participant.nunique()),
    ("Annotated recordings", len(unique_annotations)),
    ("Annotators", annotations.labeller.nunique()),
    ("Annotated recording samples", unique_annotations.n_samples.sum()),
    ("Annotated recording duration (min)", unique_annotations.duration_min.sum()),
    ("Annotation samples including repeated labels", annotations.n_samples.sum()),
    ("Nonzero annotation samples", annotations.nonzero_label_samples.sum()),
    ("Mean annotation completeness (%)", annotations.per_complete_calculated.mean()),
    ("Recordings with annotation files (%)", 100*i.has_annotation.mean()),
    ("Valid samples at confidence 0.3", q.valid_samples.sum()),
    ("Valid samples (%)", 100*q.valid_samples.sum()/q.total_samples.sum()),
    ("Valid nonzero processed-label samples", q.valid_labelled_samples.sum()),
    ("Confidence outside valid range", q.confidence_outside_0_1.sum()),
    ("Duplicate timestamps", r.duplicate_timestamps.sum()),
    ("Nonmonotonic timestamps", r.nonmonotonic_timestamps.sum()),
    ("Nonfinite timestamps", r.nonfinite_timestamps.sum()),
    ("Large timestamp gaps", r.large_timestamp_gaps.sum()),
    ("Missing head drift metadata", r.HeadDrift_deg.isna().sum()),
    ("Exact annotation timestamp matches", alignment.exact_timestamp_match.sum()),
    ("Pair-level mean kappa", agreement.kappa_labelled.mean()),
    ("Recording-level mean kappa", recording_agreement.kappa_labelled.mean()),
    ("Synthetic experiments", len(experiments)),
    ("Nonzero synthetic experiments", (experiments.requested_offset_ms != 0).sum()),
    ("Synthetic boundary peaks", experiments.boundary_peak.sum())
], columns=["metric", "value"])

dataset.to_csv(
    OUT / "02_dataset_summary.csv",
    index=False
)

print("\n=== DATASET SUMMARY ===")
print(dataset.to_string(index=False))

# ==================================================
# 3. INTEGRATED CONFIDENCE ANALYSIS
# ==================================================

rows = []

for archive in ARCHIVES:

    for threshold in [0.3, 0.5, 0.7, 0.9]:

        subset = f"confidence_{threshold}"

        retained = confidence[
            (confidence.archive == archive)
            & np.isclose(confidence.threshold, threshold)
        ].iloc[0]

        for axis in ["azimuth", "elevation"]:

            c = correlation[
                (correlation.archive == archive)
                & (correlation.axis == axis)
                & (correlation.subset == subset)
            ].iloc[0]

            l = lags[
                (lags.archive == archive)
                & (lags.axis == axis)
                & (lags.subset == subset)
            ].iloc[0]

            v = vor[
                (vor.archive == archive)
                & (vor.axis == axis)
                & (vor.subset == subset)
                & (vor.model == "huber")
                & (vor.alignment == "fitted_lag")
            ].iloc[0]

            o = offsets[
                (offsets.archive == archive)
                & (offsets.axis == axis)
                & np.isclose(
                    offsets.confidence_threshold,
                    threshold
                )
            ].iloc[0]

            rows.append({
                "archive": archive,
                "axis": axis,
                "confidence_threshold": threshold,
                "retained_samples": retained.retained_samples,
                "retained_pct": retained.retained_pct,
                "mean_pearson_r": c.mean_pearson,
                "median_pearson_r": c.median_pearson,
                "median_spearman_r": c.median_spearman,
                "median_baseline_lag_ms": l.median_lag_ms,
                "baseline_lag_sd_ms": l.sd_lag_ms,
                "median_peak_correlation": l.median_peak_r,
                "median_huber_gain": v.median_gain,
                "median_huber_rmse": v.median_rmse,
                "median_huber_r2": v.median_r2,
                "absolute_offset_mae_ms": o.absolute_mae_ms,
                "absolute_offset_rmse_ms": o.absolute_rmse_ms,
                "absolute_offset_bias_ms": o.absolute_bias_ms,
                "absolute_within_10ms_pct": o.absolute_within_10ms_pct,
                "adjusted_offset_mae_ms": o.adjusted_mae_ms,
                "adjusted_within_10ms_pct": o.adjusted_within_10ms_pct,
                "median_peak_width_ms": o.median_peak_width_ms,
                "boundary_peaks": o.boundary_peaks
            })

integrated = pd.DataFrame(rows)

integrated.to_csv(
    OUT / "03_integrated_confidence_results.csv",
    index=False
)

print("\n=== INTEGRATED PRIMARY RESULTS ===")

print(
    integrated[
        integrated.archive == PRIMARY
    ].round(4).to_string(index=False)
)

# ==================================================
# 4. CONFIDENCE EFFECT SIZES
# ==================================================

effects = []

metrics = [
    "retained_pct",
    "mean_pearson_r",
    "median_baseline_lag_ms",
    "baseline_lag_sd_ms",
    "median_huber_gain",
    "median_huber_rmse",
    "absolute_offset_mae_ms",
    "absolute_offset_rmse_ms",
    "absolute_within_10ms_pct",
    "median_peak_width_ms"
]

for (archive, axis), g in integrated.groupby(
    ["archive", "axis"]
):

    low = g[np.isclose(g.confidence_threshold, 0.3)].iloc[0]
    high = g[np.isclose(g.confidence_threshold, 0.9)].iloc[0]

    for metric in metrics:

        a = float(low[metric])
        b = float(high[metric])

        effects.append({
            "archive": archive,
            "axis": axis,
            "metric": metric,
            "confidence_0.3": a,
            "confidence_0.9": b,
            "absolute_change": b-a,
            "relative_magnitude_change_pct": (
                100*(abs(b)-abs(a))/abs(a)
                if a != 0 else np.nan
            )
        })

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT / "04_confidence_effect_sizes.csv",
    index=False
)

# ==================================================
# 5. LABEL-SPECIFIC ANALYSIS
# ==================================================

label_corr = correlation[
    correlation.subset.str.startswith("label_")
    & correlation.axis.isin(["azimuth", "elevation"])
]

label_lag = lags[
    lags.subset.str.startswith("label_")
]

label_vor = vor[
    vor.subset.str.startswith("label_")
    & (vor.model == "huber")
    & (vor.alignment == "fitted_lag")
]

keys = ["archive", "axis", "subset"]

label_summary = (
    label_corr[
        keys + [
            "mean_pearson",
            "median_pearson",
            "median_spearman",
            "total_samples"
        ]
    ]
    .merge(
        label_lag[
            keys + [
                "median_lag_ms",
                "sd_lag_ms",
                "median_peak_r"
            ]
        ],
        on=keys,
        validate="one_to_one"
    )
    .merge(
        label_vor[
            keys + [
                "median_gain",
                "median_rmse",
                "median_mae",
                "median_r2"
            ]
        ],
        on=keys,
        validate="one_to_one"
    )
)

label_summary.to_csv(
    OUT / "05_label_specific_results.csv",
    index=False
)

# ==================================================
# 6. ARCHIVE SENSITIVITY
# ==================================================

a = integrated[
    integrated.archive == ARCHIVES[0]
].drop(columns="archive")

b = integrated[
    integrated.archive == ARCHIVES[1]
].drop(columns="archive")

keys = ["axis", "confidence_threshold"]

comparison = a.merge(
    b,
    on=keys,
    suffixes=("_A", "_B"),
    validate="one_to_one"
)

for metric in metrics:

    comparison[f"{metric}_difference"] = (
        comparison[f"{metric}_B"]
        - comparison[f"{metric}_A"]
    )

comparison.to_csv(
    OUT / "06_archive_sensitivity.csv",
    index=False
)

# ==================================================
# 7. SYNTHETIC RECOVERY FAILURE ANALYSIS
# ==================================================

e = experiments[
    experiments.requested_offset_ms != 0
].copy()

e["absolute_error_magnitude_ms"] = (
    e.absolute_error_ms.abs()
)

e["adjusted_error_magnitude_ms"] = (
    e.adjusted_error_ms.abs()
)

failures = e[
    (e.adjusted_error_magnitude_ms > 10)
    | e.boundary_peak
    | e.baseline_boundary
].copy()

failures = failures.sort_values(
    "adjusted_error_magnitude_ms",
    ascending=False
)

failures.to_csv(
    OUT / "07_offset_failure_cases.csv",
    index=False
)

print("\n=== OFFSET FAILURE ANALYSIS ===")

print("Flagged experiments:", len(failures))

print(
    failures.head(15)[[
        "archive",
        "participant",
        "trial",
        "axis",
        "confidence_threshold",
        "requested_offset_ms",
        "adjusted_error_ms",
        "boundary_peak",
        "baseline_boundary"
    ]].to_string(index=False)
)

# ==================================================
# 8. RECORDING-LEVEL MASTER TABLE
# ==================================================

keys = ["archive", "participant", "trial"]

master = recordings.merge(
    quality[
        keys + [
            "valid_samples",
            "valid_pct",
            "valid_labelled_samples",
            "valid_sample_minutes"
        ]
    ],
    on=keys,
    validate="one_to_one"
)

master = master.merge(
    inventory[keys + ["has_annotation"]],
    on=keys,
    validate="one_to_one"
)

master.to_csv(
    OUT / "08_recording_master_table.csv",
    index=False
)

# ==================================================
# 9. PARTICIPANT-LEVEL MASTER TABLE
# ==================================================

participant = (
    master.groupby(["archive", "participant"])
    .agg(
        recordings=("trial", "size"),
        total_samples=("n_samples", "sum"),
        duration_minutes=("duration_min", "sum"),
        valid_samples=("valid_samples", "sum"),
        annotated_recordings=("has_annotation", "sum")
    )
    .reset_index()
)

participant["valid_pct"] = (
    100*participant.valid_samples
    / participant.total_samples
)

participant.to_csv(
    OUT / "09_participant_master_table.csv",
    index=False
)

# ==================================================
# 10. METHODOLOGICAL LIMITATIONS
# ==================================================

limitations = """
DATASET AND ANALYSIS LIMITATIONS

1. Archive 11673717 is provisionally designated as
   the primary archive. Official identity requires
   documentation verification.

2. The downloaded archives contain 20 participant
   IDs, while the publication reports 19 participants.

3. The two archives contain the same recordings and
   are not independent datasets.

4. Individual annotation files cover 37 recordings.
   Processed labels and individual annotation labels
   must not be assumed to share identical semantics.

5. Semantic label definitions, task mapping, velocity
   units and coordinate conventions require verification.

6. The approximately 300 Hz time grid represents
   processed data, not necessarily native sensor rates.

7. Apparent cross-correlation lags are not independently
   verified hardware synchronization errors.

8. Effective compensatory regression gains are not
   necessarily clinical VOR gains.

9. Confidence thresholds change the observation
   population and potentially behavioral composition.

10. Baseline-adjusted synthetic recovery uses the
    original unperturbed recording and is oracle-assisted.

11. Correlation peak width measures ambiguity, not
    calibrated statistical uncertainty.

12. Regression results are descriptive in-sample fits.

13. Repeated offsets, axes, recordings and archive
    versions must not be treated as independent subjects.

14. Participant-level held-out evaluation and uncertainty
    calibration remain outstanding.

15. Eight confidence values above one were retained
    in the initial quality analysis but excluded from
    subsequent correlation analyses. This explains the
    small discrepancy in retained sample counts.
"""

(OUT / "10_methodological_limitations.txt").write_text(
    limitations.strip() + "\n"
)

print("\n=== CONSOLIDATION COMPLETE ===")
print("Recording master rows:", len(master))
print("Participant master rows:", len(participant))
print("Integrated confidence rows:", len(integrated))
print("Output directory:", OUT)

for f in sorted(OUT.iterdir()):
    print(f.name)

