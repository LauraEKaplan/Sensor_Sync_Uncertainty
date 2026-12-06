"""
Investigation: why do our estimates come out about 15 ms below the delay we added?

On the authors' aligned data (no added delay), our reflex model finds that the eye
best matches the head signal from about 15 ms earlier: the eye seems to lag the head.
This script runs the checks that separate the possible causes. It reads the .mat files
with its own loader and does not use or change data_prep.py.

Tests
-----
    1. One lag per recording (all 68): is the 15 ms the same everywhere?
    2. Eye velocity rebuilt from the unfiltered eye direction: does the authors' filter cause it?
    3. Horizontal and vertical separately: do both directions show the same lag?
    4. Lag against time within each recording: does it drift?
    5. The authors' own alignment method (speeds, calibration routine only): does it find 0 ms
       on their aligned data, while our method finds about 15 ms?
    6. Our method inside vs outside the calibration routine.
    7. ProcessData vs ProcessData_cleaned.

Sign convention for every lag below: lag_ms is the shift k that best satisfies
    eye velocity(t) ≈ -gain × head velocity(t + k).
A negative lag means the eye matches an earlier head signal: the eye lags the head.

Run from the repository folder:  python investigations/lag_15ms/run_lag_tests.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from tqdm import tqdm

DATA_FOLDER = Path(r"C:\Users\Jumbo\Documents\Courses\2026 Fall\CS 152 - Scientific ML\Final Project\Gaze-in-Wild")
OUTPUT_FOLDER = Path(__file__).resolve().parent / "results"
SAMPLING_RATE_HZ = 300
LARGEST_LAG_IN_SAMPLES = 30                       # search -100 to +100 ms
MIN_EYE_TRACKER_CONFIDENCE = 0.3
MIN_HEAD_SPEED_DEG_PER_S = 10.0
MAX_EYE_SPEED_DEG_PER_S = 120.0
SEGMENT_LENGTH_SAMPLES = 30 * SAMPLING_RATE_HZ


# =============================================================================
# Loading (isolated from data_prep.py)
# =============================================================================

def angular_velocity_from_direction(direction_vectors: np.ndarray) -> np.ndarray:
    """Horizontal and vertical angular velocity (deg/s) from unit direction vectors.

    Follows the authors' code: [az, el] = cart2sph(-x, z, y), then a centred difference
    sin(angle(t+1) - angle(t-1)) / (2 sample steps), with the end values repeated.
    """
    x, y, z = direction_vectors[:, 0], direction_vectors[:, 1], direction_vectors[:, 2]
    horizontal_angle = np.arctan2(z, -x)
    vertical_angle = np.arctan2(y, np.hypot(-x, z))
    velocities = []
    for angle in (horizontal_angle, vertical_angle):
        centred = np.degrees(np.sin(angle[2:] - angle[:-2])) * SAMPLING_RATE_HZ / 2
        velocities.append(np.concatenate([[centred[0]], centred, [centred[-1]]]))
    return np.column_stack(velocities)


def load_recording(participant: int, trial: int, data_version: str) -> dict:
    source = loadmat(DATA_FOLDER / data_version / f"PrIdx_{participant}_TrIdx_{trial}.mat",
                     squeeze_me=True, struct_as_record=False)["ProcessData"]
    eye, head = source.ETG, source.IMU
    return {
        "participant": participant, "trial": trial, "data_version": data_version,
        "eye_velocity_released": np.column_stack([eye.Az_Vel, eye.El_Vel]),
        "eye_velocity_from_filtered_direction": angular_velocity_from_direction(eye.EIHvector),
        "eye_velocity_from_unfiltered_direction": angular_velocity_from_direction(eye.EIHvector_raw),
        "head_velocity": np.column_stack([head.Az_Vel, head.El_Vel]),
        "eye_speed_authors": np.asarray(eye.EIH_vel, float),
        "head_speed_authors": np.asarray(head.Head_Vel, float),
        "confidence": np.asarray(eye.Confidence, float),
        "eye_tracker_calibration": np.asarray(source.calib_flag, float) > 0,
        "authors_delay_seconds": float(source.ETG_toff),
    }


def list_recordings(data_version: str) -> list:
    pattern = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)\.mat$")
    found = [tuple(map(int, pattern.search(f.name).groups())) for f in (DATA_FOLDER / data_version).glob("*.mat")]
    return sorted(found)


# =============================================================================
# Lag estimation
# =============================================================================

def moments_where_eye_and_head_can_cancel(recording: dict, eye_velocity: np.ndarray) -> np.ndarray:
    head = recording["head_velocity"]
    usable = (recording["confidence"] >= MIN_EYE_TRACKER_CONFIDENCE) & np.isfinite(eye_velocity).all(1) \
        & np.isfinite(head).all(1)
    head_speed = np.hypot(head[:, 0], head[:, 1])
    eye_speed = np.hypot(eye_velocity[:, 0], eye_velocity[:, 1])
    return usable & (head_speed > MIN_HEAD_SPEED_DEG_PER_S) & (eye_speed < MAX_EYE_SPEED_DEG_PER_S)


def refine_between_samples(scores: np.ndarray, best_index: int) -> float:
    """Parabola through the lowest score and its neighbours; returns a fractional index."""
    if 0 < best_index < len(scores) - 1:
        left, middle, right = scores[best_index - 1: best_index + 2]
        curvature = left - 2 * middle + right
        if curvature > 0:
            return best_index + 0.5 * (left - right) / curvature
    return float(best_index)


def reflex_lag_ms(eye_velocity: np.ndarray, head_velocity: np.ndarray, selected: np.ndarray,
                  directions=(0, 1)) -> float:
    """Lag (ms) minimising the reflex-model leftovers, one gain per direction (gain >= 0)."""
    sample_numbers = np.flatnonzero(selected)
    sample_numbers = sample_numbers[(sample_numbers >= LARGEST_LAG_IN_SAMPLES)
                                    & (sample_numbers < len(selected) - LARGEST_LAG_IN_SAMPLES)]
    if len(sample_numbers) < 2 * SAMPLING_RATE_HZ:
        return np.nan
    shifts = np.arange(-LARGEST_LAG_IN_SAMPLES, LARGEST_LAG_IN_SAMPLES + 1)
    leftovers = np.zeros(len(shifts))
    eye = eye_velocity[sample_numbers][:, directions]
    for position, shift in enumerate(shifts):
        head = head_velocity[sample_numbers + shift][:, directions]
        sum_eye_times_head = (eye * head).sum(0)
        sum_head_squared = (head ** 2).sum(0)
        gain = np.clip(-sum_eye_times_head / sum_head_squared, 0, None)
        leftovers[position] = ((eye ** 2).sum(0) + 2 * gain * sum_eye_times_head + gain ** 2 * sum_head_squared).sum()
    best = refine_between_samples(leftovers, int(np.argmin(leftovers)))
    return (best - LARGEST_LAG_IN_SAMPLES) / SAMPLING_RATE_HZ * 1000


def authors_style_speed_lag_ms(recording: dict) -> float:
    """The authors' alignment idea: cross-correlate eye SPEED and head SPEED during the calibration routine.

    Each speed is divided by its sum (as in their findTimeShift), no mean removed, and the
    shift with the largest correlation wins. Returned in our sign convention.
    """
    calibration = np.flatnonzero(recording["eye_tracker_calibration"])
    if len(calibration) == 0:
        return np.nan
    first = max(calibration[0] - SAMPLING_RATE_HZ // 2, LARGEST_LAG_IN_SAMPLES)
    last = min(calibration[-1] + SAMPLING_RATE_HZ // 2, len(recording["confidence"]) - LARGEST_LAG_IN_SAMPLES - 1)
    window = np.arange(first, last)
    eye_speed = np.nan_to_num(recording["eye_speed_authors"])
    head_speed = np.nan_to_num(recording["head_speed_authors"])
    eye_part = eye_speed[window] / eye_speed[window].sum()
    shifts = np.arange(-LARGEST_LAG_IN_SAMPLES, LARGEST_LAG_IN_SAMPLES + 1)
    correlation = np.array([(eye_part * (head_speed[window + shift] / head_speed[window + shift].sum())).sum()
                            for shift in shifts])
    best = refine_between_samples(-correlation, int(np.argmax(correlation)))
    return (best - LARGEST_LAG_IN_SAMPLES) / SAMPLING_RATE_HZ * 1000


# =============================================================================
# Run every test on every recording
# =============================================================================

def measure_recording(recording: dict) -> tuple:
    released = recording["eye_velocity_released"]
    head = recording["head_velocity"]
    selected = moments_where_eye_and_head_can_cancel(recording, released)
    in_calibration = recording["eye_tracker_calibration"]

    row = {"participant": recording["participant"], "trial": recording["trial"],
           "data_version": recording["data_version"],
           "authors_delay_ms": recording["authors_delay_seconds"] * 1000,
           # Test 1 (and baseline for the others)
           "lag_ms_released_eye": reflex_lag_ms(released, head, selected),
           # Test 3
           "lag_ms_horizontal_only": reflex_lag_ms(released, head, selected, directions=(0,)),
           "lag_ms_vertical_only": reflex_lag_ms(released, head, selected, directions=(1,)),
           # Test 5
           "lag_ms_authors_speed_method": authors_style_speed_lag_ms(recording),
           # Test 6
           "lag_ms_inside_calibration": reflex_lag_ms(released, head, selected & in_calibration),
           "lag_ms_outside_calibration": reflex_lag_ms(released, head, selected & ~in_calibration)}
    # Test 2: rebuild eye velocity from the direction vectors (each with its own selection)
    for name in ["eye_velocity_from_filtered_direction", "eye_velocity_from_unfiltered_direction"]:
        rebuilt = recording[name]
        row[f"lag_ms_{name.replace('eye_velocity_', '')}"] = reflex_lag_ms(
            rebuilt, head, moments_where_eye_and_head_can_cancel(recording, rebuilt))
        row[f"match_{name.replace('eye_velocity_', '')}_vs_released"] = np.corrcoef(
            rebuilt[:, 0], released[:, 0])[0, 1]

    # Test 4: one lag per 30-second segment
    segment_rows = []
    for segment_index, first in enumerate(range(0, len(selected) - SEGMENT_LENGTH_SAMPLES + 1, SEGMENT_LENGTH_SAMPLES)):
        piece_mask = np.zeros_like(selected)
        piece_mask[first: first + SEGMENT_LENGTH_SAMPLES] = selected[first: first + SEGMENT_LENGTH_SAMPLES]
        segment_rows.append({"participant": recording["participant"], "trial": recording["trial"],
                             "data_version": recording["data_version"], "segment_index": segment_index,
                             "minutes_into_recording": first / SAMPLING_RATE_HZ / 60,
                             "lag_ms": reflex_lag_ms(released, head, piece_mask)})
    return row, segment_rows


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    recording_rows, segment_rows = [], []
    for data_version in ["ProcessData", "ProcessData_cleaned"]:              # Test 7
        for participant, trial in tqdm(list_recordings(data_version), desc=data_version):
            row, segments = measure_recording(load_recording(participant, trial, data_version))
            recording_rows.append(row)
            segment_rows.extend(segments)
    by_recording = pd.DataFrame(recording_rows)
    by_segment = pd.DataFrame(segment_rows)
    by_recording.round(3).to_csv(OUTPUT_FOLDER / "lag_by_recording.csv", index=False)
    by_segment.round(3).to_csv(OUTPUT_FOLDER / "lag_by_segment.csv", index=False)

    lag_columns = [c for c in by_recording.columns if c.startswith("lag_ms")]
    summary = by_recording.groupby("data_version")[lag_columns].describe(percentiles=[0.25, 0.5, 0.75])
    summary = summary.loc[:, (slice(None), ["count", "25%", "50%", "75%", "std"])].round(1)
    summary.T.to_csv(OUTPUT_FOLDER / "summary.csv")
    print(summary.T.to_string())

    print("\nTest 2, how closely rebuilt eye velocity matches the released one (correlation, median):")
    print(by_recording.filter(like="match_").median().round(4).to_string())

    print("\nTest 1, median lag per participant (ProcessData, released eye velocity):")
    print(by_recording[by_recording.data_version == "ProcessData"].groupby("participant")
          .lag_ms_released_eye.median().round(1).to_string())

    slopes = []
    for (version, participant, trial), group in by_segment.dropna().groupby(["data_version", "participant", "trial"]):
        if len(group) >= 4:
            slopes.append({"data_version": version, "slope_ms_per_minute":
                           np.polyfit(group.minutes_into_recording, group.lag_ms, 1)[0]})
    slopes = pd.DataFrame(slopes)
    print("\nTest 4, change in lag per minute within a recording (median, middle 50%):")
    print(slopes.groupby("data_version").slope_ms_per_minute.describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_string())

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    processed = by_recording[by_recording.data_version == "ProcessData"]
    axes[0].hist(processed.lag_ms_released_eye, bins=30, label="our reflex fit (whole recording)", alpha=0.7)
    axes[0].hist(processed.lag_ms_authors_speed_method, bins=30, label="authors' speed cross-correlation\n(calibration routine)", alpha=0.7)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Lag on the authors' aligned data (ms)\nnegative = eye lags head")
    axes[0].set_ylabel("Number of recordings")
    axes[0].set_title("Lag left after the authors' alignment, one value per recording")
    axes[0].legend(fontsize=8)
    for version, group in by_segment.dropna().groupby("data_version"):
        axes[1].scatter(group.minutes_into_recording, group.lag_ms, s=4, alpha=0.4, label=version)
    axes[1].set_ylim(-100, 100)
    axes[1].set_xlabel("Minutes into the recording")
    axes[1].set_ylabel("Lag in a 30-second segment (ms)")
    axes[1].set_title("Does the lag drift during a recording?")
    axes[1].legend(fontsize=8)
    figure.savefig(OUTPUT_FOLDER / "lag_tests.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
