"""
data_prep.py — the data steps every notebook shares.

We keep these steps in one place so that all three techniques see exactly the
same recordings, the same selected moments, and the same known delays.

Steps, in the order we use them
-------------------------------
    1. Settings            every number we chose, in one place
    2. Loading             read a recording from the Gaze-in-Wild files
    3. Fast copies         save a small copy of each recording so reloading is quick
    4. Choosing moments    keep only the moments where eye and head can cancel
    5. Adding a delay      shift the head signal by a delay we know
    6. Segments            cut each recording into equal pieces we estimate separately
    7. Participant folds   which participants a learned model may train on
    8. Saving results      where figures, tables and hand-off files go

Every choice marked "provisional" is listed in DECISIONS.md with the reason for it.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# 1. Settings
# =============================================================================

# --- Where things are ------------------------------------------------------------
REPOSITORY_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = Path(os.environ.get(
    "GIW_DATA_FOLDER",
    r"C:\Users\Jumbo\Documents\Courses\2026 Fall\CS 152 - Scientific ML\Final Project\Gaze-in-Wild",
))
# Which version of the recordings to load. Both are the authors' processed recordings,
# already aligned with their delay estimate. "ProcessData_cleaned" changes only the head
# signal; in investigations/lag_15ms both versions gave the same delays.
AVAILABLE_DATA_VERSIONS = ("ProcessData", "ProcessData_cleaned")
DATA_VERSION = "ProcessData"                         # provisional
LABELS_FOLDER = DATA_FOLDER / "LabelData"            # gaze-event labels only, no signals
FAST_COPY_FOLDER = REPOSITORY_FOLDER / "cache"
RESULTS_FOLDER = REPOSITORY_FOLDER / "results"

# --- The signals -------------------------------------------------------------------
SAMPLING_RATE_HZ = 300                # samples per second in the processed files
MIN_EYE_TRACKER_CONFIDENCE = 0.3      # below this we do not trust the eye position (same as the authors)

# --- Moments where eye and head can cancel (provisional) ------------------------------
# The cancellation is only valid while the head is moving and the eyes are fixed
# on a target. During a saccade (a fast jump of the eyes to a new target) the eye
# moves much faster than the head, so we leave those moments out.
MIN_HEAD_SPEED_DEG_PER_S = 10.0
MAX_EYE_SPEED_DEG_PER_S = 120.0

# Which part of each recording to take those moments from:
#   "everyday"            the whole recording (everyday activity plus the calibration routine)
#   "calibration_routine" only the eye tracker's calibration routine at the start, where the
#                         participant keeps their eyes on a target and deliberately moves their head
# The authors aligned each recording on its calibration routine. There our reflex model finds
# about 0 ms of leftover lag; in everyday activity it finds about 15 ms (investigations/lag_15ms).
#
# We set the moments separately for training (learned techniques only) and for testing
# (every technique), so we can, for example, train on everyday activity and still test
# every technique on the same calibration-routine data.
#
# TEMPORARY RESTRICTION (preliminary report): both are "calibration_routine". This uses
# about 12 minutes of usable moments instead of about 150, so training is quick. For the
# final report we plan to switch back to "everyday".
AVAILABLE_MOMENTS = ("everyday", "calibration_routine")
MOMENTS_FOR_TRAINING = "calibration_routine"         # temporary, see above
MOMENTS_FOR_TESTING = "calibration_routine"          # temporary, see above

# --- Segments (provisional) ---------------------------------------------------------------
# The calibration routine is short (median 13 s per recording), so we use 10-second segments.
# With everyday moments, 30-second segments worked well. Learned techniques must accept any
# segment length, so changing this never forces a redesign.
SEGMENT_LENGTH_SECONDS = 10.0
MIN_SELECTED_SECONDS_PER_SEGMENT = 2.0   # skip segments with too few usable moments

# --- Delays (in seconds) --------------------------------------------------------------------
# Sign convention: a positive delay means the head signal arrives LATE.
#     delayed_head(t) = head(t - delay)
# To undo a delay d, we compare eye(t) with delayed_head(t + d).
SEARCH_DELAY_RANGE_SECONDS = (-0.40, 0.40)   # every technique searches this range
# Learned techniques (02, 03) train only on delays inside this range (interpolation);
# the delays outside it test extrapolation. Provisional.
TRAINING_DELAY_RANGE_SECONDS = (-0.10, 0.10)
EXTRAPOLATION_TEST_DELAYS_SECONDS = [-0.30, -0.20, -0.15, 0.15, 0.20, 0.30]

# --- Participants held out for testing learned techniques ----------------------------------
# Same participants the Gaze-in-Wild authors held out, one at a time.
HELD_OUT_PARTICIPANTS = [1, 2, 3, 6, 8, 9, 12, 16, 17, 22]
RANDOM_SEED = 0


# =============================================================================
# 2. Loading
# =============================================================================

_RECORDING_FILE_PATTERN = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)\.mat$")
_LABEL_FILE_PATTERN = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)_Lbr_(\d+)\.mat$")


def _checked_data_version() -> str:
    """The recordings folder to read, after checking DATA_VERSION is one we know how to load.

    Each version gets its own fast copies (section 3), so switching never mixes versions.
    """
    if DATA_VERSION not in AVAILABLE_DATA_VERSIONS:
        raise ValueError(f"DATA_VERSION must be one of {AVAILABLE_DATA_VERSIONS}, not {DATA_VERSION!r}")
    return DATA_VERSION


def list_recordings() -> pd.DataFrame:
    """One row per recording: participant, trial, and which labellers labelled it (if any)."""
    labellers_by_recording = {}
    for label_file in LABELS_FOLDER.glob("*.mat"):
        match = _LABEL_FILE_PATTERN.search(label_file.name)
        if match:
            participant, trial, labeller = map(int, match.groups())
            labellers_by_recording.setdefault((participant, trial), []).append(labeller)

    rows = []
    for recording_file in (DATA_FOLDER / _checked_data_version()).glob("*.mat"):
        match = _RECORDING_FILE_PATTERN.search(recording_file.name)
        if match:
            participant, trial = map(int, match.groups())
            labellers = sorted(labellers_by_recording.get((participant, trial), []))
            rows.append({"participant": participant, "trial": trial, "labellers": labellers})
    return pd.DataFrame(rows).sort_values(["participant", "trial"]).reset_index(drop=True)


def load_recording_from_source(participant: int, trial: int) -> pd.DataFrame:
    """Read one recording from the original .mat file.

    One row per sample. Velocities are in degrees per second:
        horizontal = left/right rotation, vertical = up/down rotation.
    The authors' own delay estimate is kept in recording.attrs["authors_delay_seconds"].
    """
    from scipy.io import loadmat

    file_path = DATA_FOLDER / _checked_data_version() / f"PrIdx_{participant}_TrIdx_{trial}.mat"
    source = loadmat(file_path, squeeze_me=True, struct_as_record=False)["ProcessData"]
    recording = pd.DataFrame({
        "time_seconds": source.T,
        "eye_horizontal_velocity": source.ETG.Az_Vel,    # eye rotation inside the head
        "eye_vertical_velocity": source.ETG.El_Vel,
        "head_horizontal_velocity": source.IMU.Az_Vel,   # head rotation
        "head_vertical_velocity": source.IMU.El_Vel,
        "eye_tracker_confidence": source.ETG.Confidence,
        # Marks the eye tracker's own calibration routine at the start of a recording.
        "eye_tracker_calibration_flag": source.calib_flag,
    }).astype("float64")
    recording.attrs = {"participant": participant, "trial": trial,
                       "authors_delay_seconds": float(source.ETG_toff)}
    return recording


def load_labels(participant: int, trial: int) -> pd.DataFrame:
    """Every labeller's gaze-event labels for one recording, one row per (sample, labeller).

    The three techniques do not need labels; the data audit uses them.
    """
    from scipy.io import loadmat

    tables = []
    for label_file in sorted(LABELS_FOLDER.glob(f"PrIdx_{participant}_TrIdx_{trial}_Lbr_*.mat")):
        labeller = int(_LABEL_FILE_PATTERN.search(label_file.name).group(3))
        labels = loadmat(label_file, squeeze_me=True, struct_as_record=False)["LabelData"].Labels
        tables.append(pd.DataFrame({"sample": np.arange(len(labels)), "labeller": labeller,
                                    "label": labels.astype(int)}))
    if not tables:
        return pd.DataFrame(columns=["sample", "labeller", "label"])
    return pd.concat(tables, ignore_index=True)


# =============================================================================
# 3. Fast copies
# =============================================================================
# Reading the .mat files is slow enough to notice when we loop over many recordings,
# so the first time we read a recording we save a small parquet copy of the columns we use.

def _fast_copy_path(participant: int, trial: int) -> Path:
    return FAST_COPY_FOLDER / _checked_data_version() / f"P{participant:02d}_T{trial}.parquet"


def read_recording(participant: int, trial: int) -> pd.DataFrame:
    """Read one recording, using (and creating, if needed) its fast copy."""
    copy_path = _fast_copy_path(participant, trial)
    details_path = copy_path.with_suffix(".json")
    if not copy_path.exists():
        recording = load_recording_from_source(participant, trial)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        recording.to_parquet(copy_path)
        details_path.write_text(json.dumps(recording.attrs))
    recording = pd.read_parquet(copy_path)
    recording.attrs = json.loads(details_path.read_text())
    return recording


def describe_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    """Add length (seconds) and the authors' delay to a list of recordings, reading each one."""
    from tqdm.auto import tqdm

    rows = []
    for _, row in tqdm(recordings.iterrows(), total=len(recordings), desc="reading recordings"):
        recording = read_recording(row.participant, row.trial)
        rows.append({**row.to_dict(),
                     "length_seconds": len(recording) / SAMPLING_RATE_HZ,
                     "authors_delay_seconds": recording.attrs["authors_delay_seconds"]})
    return pd.DataFrame(rows)


# =============================================================================
# 4. Choosing moments
# =============================================================================

def usable_sample_mask(recording: pd.DataFrame) -> np.ndarray:
    """True where the eye tracker is confident and no velocity is missing.

    Confidence must also lie between 0 and 1: a few samples fall outside that range
    (found in our partner's statistics, SciML_Gaze/), and we do not trust those either.
    """
    velocities = recording[["eye_horizontal_velocity", "eye_vertical_velocity",
                            "head_horizontal_velocity", "head_vertical_velocity"]].to_numpy()
    confidence = recording.eye_tracker_confidence.to_numpy()
    confident = (confidence >= MIN_EYE_TRACKER_CONFIDENCE) & (confidence <= 1.0)
    return confident & np.isfinite(velocities).all(axis=1)


def cancellation_valid_mask(eye_velocity: np.ndarray, head_velocity: np.ndarray) -> np.ndarray:
    """True at moments where eye and head velocity should cancel (the reflex's domain of validity).

    eye_velocity, head_velocity: arrays of shape (samples, 2) = (horizontal, vertical).
    We only use the eye signal and the head signal as recorded (after any added delay),
    never the hand labels, so the same rule works on recordings nobody labelled.
    """
    head_speed = np.hypot(head_velocity[:, 0], head_velocity[:, 1])
    eye_speed = np.hypot(eye_velocity[:, 0], eye_velocity[:, 1])
    return (head_speed > MIN_HEAD_SPEED_DEG_PER_S) & (eye_speed < MAX_EYE_SPEED_DEG_PER_S)


# =============================================================================
# 5. Adding a delay
# =============================================================================

def add_known_delay(head_velocity: np.ndarray, delay_seconds: float):
    """Make the head signal arrive `delay_seconds` late: delayed_head(t) = head(t - delay).

    This is the only place in the project where a known delay is created, and only
    the head signal is changed. Delays that are not a whole number of samples are
    handled by straight-line interpolation between neighbouring samples.

    Returns (delayed_head_velocity, inside_recording), where inside_recording is False
    for samples that would need head data from before the start or after the end.
    """
    head_velocity = np.asarray(head_velocity, dtype=float)
    sample_numbers = np.arange(head_velocity.shape[0])
    source_sample_numbers = sample_numbers - delay_seconds * SAMPLING_RATE_HZ
    inside_recording = (source_sample_numbers >= 0) & (source_sample_numbers <= sample_numbers[-1])
    if head_velocity.ndim == 1:
        return np.interp(source_sample_numbers, sample_numbers, head_velocity), inside_recording
    delayed = np.column_stack([np.interp(source_sample_numbers, sample_numbers, head_velocity[:, column])
                               for column in range(head_velocity.shape[1])])
    return delayed, inside_recording


# =============================================================================
# 6. Segments
# =============================================================================

def cut_into_segments(recording: pd.DataFrame, added_delay_seconds: float,
                      segment_length_seconds: float | None = None, moments: str | None = None) -> list:
    """Add a known delay to the whole recording, then cut it into equal segments.

    segment_length_seconds: defaults to SEGMENT_LENGTH_SECONDS.
    moments: "everyday" or "calibration_routine"; defaults to MOMENTS_FOR_TESTING.
             Learned techniques pass MOMENTS_FOR_TRAINING when building training examples.
    (Defaults are read when the function is called, so a notebook can change the settings.)

    We add the delay before cutting, so no segment loses data at its edges.
    Each segment is a dictionary with:
        participant, trial, segment_index, added_delay_seconds,
        eye_velocity, head_velocity     arrays (samples, 2), head already delayed
        usable                          confident, complete, and inside the recording
        cancellation_valid              usable AND inside the reflex's domain of validity
                                        (and inside the calibration routine, if `moments` says so)
        selected_sample_count           number of cancellation_valid samples
    Segments with fewer than MIN_SELECTED_SECONDS_PER_SEGMENT of selected moments are skipped.
    """
    segment_length_seconds = SEGMENT_LENGTH_SECONDS if segment_length_seconds is None else segment_length_seconds
    moments = MOMENTS_FOR_TESTING if moments is None else moments
    if moments not in AVAILABLE_MOMENTS:
        raise ValueError(f"moments must be one of {AVAILABLE_MOMENTS}, not {moments!r}")
    eye_velocity = recording[["eye_horizontal_velocity", "eye_vertical_velocity"]].to_numpy()
    head_velocity = recording[["head_horizontal_velocity", "head_vertical_velocity"]].to_numpy()
    delayed_head_velocity, inside_recording = add_known_delay(head_velocity, added_delay_seconds)
    usable = usable_sample_mask(recording) & inside_recording
    cancellation_valid = usable & cancellation_valid_mask(eye_velocity, delayed_head_velocity)
    if moments == "calibration_routine":
        cancellation_valid &= recording.eye_tracker_calibration_flag.to_numpy() > 0

    samples_per_segment = int(round(segment_length_seconds * SAMPLING_RATE_HZ))
    min_selected_samples = MIN_SELECTED_SECONDS_PER_SEGMENT * SAMPLING_RATE_HZ
    segments = []
    for segment_index, first_sample in enumerate(range(0, len(recording) - samples_per_segment + 1,
                                                       samples_per_segment)):
        piece = slice(first_sample, first_sample + samples_per_segment)
        selected_sample_count = int(cancellation_valid[piece].sum())
        if selected_sample_count >= min_selected_samples:
            segments.append({
                "participant": recording.attrs["participant"], "trial": recording.attrs["trial"],
                "segment_index": segment_index, "added_delay_seconds": added_delay_seconds,
                "eye_velocity": eye_velocity[piece], "head_velocity": delayed_head_velocity[piece],
                "usable": usable[piece], "cancellation_valid": cancellation_valid[piece],
                "selected_sample_count": selected_sample_count,
            })
    return segments


# =============================================================================
# 7. Participant folds
# =============================================================================

def make_participant_folds(recordings: pd.DataFrame) -> list:
    """Leave-one-participant-out folds for the learned techniques.

    In each fold one held-out participant is the test set and every other participant
    (including those without labels) can be used for training, because estimating a
    delay does not need labels.
    """
    participants = sorted(recordings.participant.unique().tolist())
    return [{"fold": fold_number, "test_participants": [held_out],
             "training_participants": [p for p in participants if p != held_out]}
            for fold_number, held_out in enumerate(HELD_OUT_PARTICIPANTS) if held_out in participants]


# =============================================================================
# 8. Saving results
# =============================================================================
# Each notebook writes to results/<notebook name>/<data settings>/ :
#     figures/             pictures
#     tables/              small csv summaries
#     for_later_notebooks/ files a later notebook reads (for example the delay estimates)
# The data-settings folder keeps results from different settings side by side, so a rerun
# with other settings never overwrites them, and notebook 04 only ever compares techniques
# that used the same settings.

def data_settings_label() -> str:
    """Folder name describing the current data settings, e.g.
    ProcessData__train-calibration_routine__test-calibration_routine__10s"""
    return (f"{_checked_data_version()}__train-{MOMENTS_FOR_TRAINING}__test-{MOMENTS_FOR_TESTING}"
            f"__{SEGMENT_LENGTH_SECONDS:g}s")


def data_settings() -> dict:
    """The current data settings, for recording alongside every estimate."""
    return {"data_version": _checked_data_version(), "moments_for_training": MOMENTS_FOR_TRAINING,
            "moments_for_testing": MOMENTS_FOR_TESTING, "segment_length_seconds": SEGMENT_LENGTH_SECONDS}


def results_path(notebook_name: str, kind: str, file_name: str) -> Path:
    path = RESULTS_FOLDER / notebook_name / data_settings_label() / kind / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(figure, notebook_name: str, file_name: str) -> Path:
    path = results_path(notebook_name, "figures", f"{file_name}.png")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_table(table: pd.DataFrame, notebook_name: str, file_name: str) -> Path:
    path = results_path(notebook_name, "tables", f"{file_name}.csv")
    table.to_csv(path, index=False)
    return path


def save_for_later_notebooks(table: pd.DataFrame, notebook_name: str, file_name: str) -> Path:
    path = results_path(notebook_name, "for_later_notebooks", f"{file_name}.parquet")
    table.to_parquet(path, index=False)
    return path


def load_from_earlier_notebook(notebook_name: str, file_name: str) -> pd.DataFrame:
    return pd.read_parquet(RESULTS_FOLDER / notebook_name / data_settings_label() / "for_later_notebooks" / f"{file_name}.parquet")
