"""
data_prep.py — the data steps every notebook shares.

All three techniques see exactly the same recordings, segments and timing errors.

Steps, in the order we use them
-------------------------------
    1. Settings            every number we chose, in one place
    2. Loading             read a recording from the Gaze-in-Wild files
    3. Fast copies         save a small copy of each recording so reloading is quick
    4. Choosing moments    which moments each technique may use
    5. Timing errors       make the head signal late by an amount we know
    6. Segments            cut each recording into equal pieces we estimate separately
    7. Participant folds   which participants a learned model may train on
    8. Saving results      where figures, tables and hand-off files go

Choices are explained in DECISIONS.md.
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
AVAILABLE_DATA_VERSIONS = ("ProcessData", "ProcessData_cleaned")   # both are the authors' aligned recordings
DATA_VERSION = "ProcessData"
LABELS_FOLDER = DATA_FOLDER / "LabelData"            # gaze-event labels only, no signals
FAST_COPY_FOLDER = REPOSITORY_FOLDER / "cache"
RESULTS_FOLDER = REPOSITORY_FOLDER / "results"

# --- The signals -------------------------------------------------------------------
SAMPLING_RATE_HZ = 300
MIN_EYE_TRACKER_CONFIDENCE = 0.3      # below this we do not trust the eye position (same as the authors)

# --- Condition: how clean the link between eye and head is ----------------------------
#   "A"  the calibration exercise only (eyes on a target, head moving): the reflex equation applies by design.
#        Every technique uses only the moments the equation can use.
#   "B"  whole recordings of ordinary activity: the reflex equation is incomplete.
#        The equation (01) still uses only its moments; the learners (02, 03) may use every
#        moment the eye tracker is confident about.
AVAILABLE_CONDITIONS = ("A", "B")
CONDITION = "A"

# Moments the reflex equation can use: head moving, eyes not jumping to a new target.
MIN_HEAD_SPEED_DEG_PER_S = 10.0
MAX_EYE_SPEED_DEG_PER_S = 120.0

# --- Desync type: what goes wrong with the timing ------------------------------------------
#   "offset"  the head signal is late by a constant amount
#   "skew"    the head clock runs at a different rate, so the lateness drifts steadily
#   "jitter"  the lateness wanders randomly (a random walk)
# Every technique gives one delay per segment and assumes it is constant inside the segment. Skew and
# jitter break that assumption: the lateness moves within each segment, around the drawn delay.
# Realistic clocks drift too little to notice in 10 s (about 6 ms per minute), so these are stress tests.
# The head signal is always the late one (one direction only).
AVAILABLE_DESYNC_TYPES = ("offset", "skew", "jitter")
DESYNC_TYPE = "offset"

TEST_OFFSET_RANGE_SECONDS = (0.0, 1.0)        # true delay of each test segment
USUAL_TRAINING_RANGE_SECONDS = (0.0, 0.2)     # delays the learned techniques practice; also where we split small/large
TRAINING_OFFSET_RANGE_SECONDS = USUAL_TRAINING_RANGE_SECONDS   # 02 can widen this to (0, 1) for the main comparison
LEARNERS_USE_EQUATION_MOMENTS = False   # True: in condition B too, learned techniques use only the equation's moments (03b comparison)
SKEW_RANGE_SECONDS_PER_MINUTE = (0.0, 0.3)    # skew: the lateness changes by up to 50 ms within a 10 s segment
JITTER_WANDER_SECONDS = 0.03                  # jitter: typical size of the wander after 10 s
TEST_TIMING_ERRORS_PER_RECORDING = 10         # random timing errors tested per recording

# Every technique searches delays in this range. It reaches past both ends of the test range.
SEARCH_DELAY_RANGE_SECONDS = (-0.1, 1.2)

# --- Segments ----------------------------------------------------------------------------
# One estimate per segment. 10 s fits inside the short calibration exercise (median 13 s).
SEGMENT_LENGTH_SECONDS = 10.0
MIN_SELECTED_SECONDS_PER_SEGMENT = 2.0        # skip segments with too few moments the equation can use

# --- Participants held out for testing learned techniques ----------------------------------
HELD_OUT_PARTICIPANTS = [1, 2, 3, 6, 8, 9, 12, 16, 17, 22]   # same as the Gaze-in-Wild authors
RANDOM_SEED = 0


def check_settings() -> None:
    for name, value, allowed in [("DATA_VERSION", DATA_VERSION, AVAILABLE_DATA_VERSIONS),
                                 ("CONDITION", CONDITION, AVAILABLE_CONDITIONS),
                                 ("DESYNC_TYPE", DESYNC_TYPE, AVAILABLE_DESYNC_TYPES)]:
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, not {value!r}")


# =============================================================================
# 2. Loading
# =============================================================================

_RECORDING_FILE_PATTERN = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)\.mat$")
_LABEL_FILE_PATTERN = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)_Lbr_(\d+)\.mat$")


def list_recordings() -> pd.DataFrame:
    """One row per recording: participant, trial, and which labellers labelled it (if any)."""
    check_settings()
    labellers_by_recording = {}
    for label_file in LABELS_FOLDER.glob("*.mat"):
        match = _LABEL_FILE_PATTERN.search(label_file.name)
        if match:
            participant, trial, labeller = map(int, match.groups())
            labellers_by_recording.setdefault((participant, trial), []).append(labeller)

    rows = []
    for recording_file in (DATA_FOLDER / DATA_VERSION).glob("*.mat"):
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

    file_path = DATA_FOLDER / DATA_VERSION / f"PrIdx_{participant}_TrIdx_{trial}.mat"
    source = loadmat(file_path, squeeze_me=True, struct_as_record=False)["ProcessData"]
    recording = pd.DataFrame({
        "time_seconds": source.T,
        "eye_horizontal_velocity": source.ETG.Az_Vel,    # eye rotation inside the head
        "eye_vertical_velocity": source.ETG.El_Vel,
        "head_horizontal_velocity": source.IMU.Az_Vel,   # head rotation
        "head_vertical_velocity": source.IMU.El_Vel,
        "eye_tracker_confidence": source.ETG.Confidence,
        "eye_tracker_calibration_flag": source.calib_flag,   # marks the calibration exercise
    }).astype("float64")
    recording.attrs = {"participant": participant, "trial": trial,
                       "authors_delay_seconds": float(source.ETG_toff)}
    return recording


def load_labels(participant: int, trial: int) -> pd.DataFrame:
    """Every labeller's gaze-event labels for one recording (used by the data audit only)."""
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

def _fast_copy_path(participant: int, trial: int) -> Path:
    return FAST_COPY_FOLDER / DATA_VERSION / f"P{participant:02d}_T{trial}.parquet"


def read_recording(participant: int, trial: int) -> pd.DataFrame:
    """Read one recording, using (and creating, if needed) a fast parquet copy."""
    check_settings()
    copy_path = _fast_copy_path(participant, trial)
    details_path = copy_path.with_suffix(".json")
    if not copy_path.exists():
        # Write under temporary names, then rename, so jobs running at the same time never read half a file.
        recording = load_recording_from_source(participant, trial)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        unique = f".{os.getpid()}.tmp"
        details_path.with_suffix(unique).write_text(json.dumps(recording.attrs))
        os.replace(details_path.with_suffix(unique), details_path)
        recording.to_parquet(copy_path.with_suffix(unique))
        os.replace(copy_path.with_suffix(unique), copy_path)
    recording = pd.read_parquet(copy_path)
    recording.attrs = json.loads(details_path.read_text())
    return recording


def describe_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    """Add length (seconds) and the authors' delay to a list of recordings."""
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
    """True where the eye tracker is confident (0.3 to 1) and no velocity is missing."""
    velocities = recording[["eye_horizontal_velocity", "eye_vertical_velocity",
                            "head_horizontal_velocity", "head_vertical_velocity"]].to_numpy()
    confidence = recording.eye_tracker_confidence.to_numpy()
    confident = (confidence >= MIN_EYE_TRACKER_CONFIDENCE) & (confidence <= 1.0)
    return confident & np.isfinite(velocities).all(axis=1)


def cancellation_valid_mask(eye_velocity: np.ndarray, head_velocity: np.ndarray) -> np.ndarray:
    """Moments the reflex equation can use: head moving, eyes not jumping. Arrays are (samples, 2)."""
    head_speed = np.hypot(head_velocity[:, 0], head_velocity[:, 1])
    eye_speed = np.hypot(eye_velocity[:, 0], eye_velocity[:, 1])
    return (head_speed > MIN_HEAD_SPEED_DEG_PER_S) & (eye_speed < MAX_EYE_SPEED_DEG_PER_S)


# =============================================================================
# 5. Timing errors
# =============================================================================
# A timing error describes how late the head signal is inside each segment:
#     lateness(t) = delay + movement(t)
# where movement is 0 for offset, a steady drift for skew and a random walk for jitter. The movement
# starts fresh in each segment and averages to 0 over it, so every segment's true delay is the drawn delay.
# Sign convention: lateness > 0 means the head signal arrives late: delayed_head(t) = head(t - lateness).

def timing_error(start_seconds: float, skew_seconds_per_second: float = 0.0,
                 jitter_wander_seconds: float = 0.0, seed: int = 0, number: int = 0) -> dict:
    return {"start_seconds": start_seconds, "skew_seconds_per_second": skew_seconds_per_second,
            "jitter_wander_seconds": jitter_wander_seconds, "seed": seed, "number": number}


def make_timing_errors(participant: int, trial: int, purpose: str, count: int) -> list:
    """Random timing errors for one recording, of the current DESYNC_TYPE.

    purpose "test" draws the delay from TEST_OFFSET_RANGE_SECONDS; "training" from
    TRAINING_OFFSET_RANGE_SECONDS. The draws depend only on the recording and purpose, so every
    technique gets exactly the same test cases.
    """
    check_settings()
    purpose_code = {"test": 1, "training": 2}[purpose]
    type_code = AVAILABLE_DESYNC_TYPES.index(DESYNC_TYPE)
    generator = np.random.default_rng([RANDOM_SEED, participant, trial, purpose_code, type_code])
    offset_range = TEST_OFFSET_RANGE_SECONDS if purpose == "test" else TRAINING_OFFSET_RANGE_SECONDS
    errors = []
    for number in range(count):
        skew_per_minute = generator.uniform(*SKEW_RANGE_SECONDS_PER_MINUTE) if DESYNC_TYPE == "skew" else 0.0
        errors.append(timing_error(
            start_seconds=float(generator.uniform(*offset_range)),
            skew_seconds_per_second=float(skew_per_minute / 60.0),
            jitter_wander_seconds=JITTER_WANDER_SECONDS if DESYNC_TYPE == "jitter" else 0.0,
            seed=int(generator.integers(2**31)), number=number))
    return errors


def lateness_in_window(error: dict, number_of_samples: int, segment: slice, segment_index: int = 0) -> np.ndarray:
    """Lateness of the head signal (seconds) at every sample of one window (a segment plus its margins).

    The movement (drift or wander) starts at the window's first sample and is shifted so that its
    average over the segment is 0. Lateness never goes below 0: the head is never early.
    """
    seconds = np.arange(number_of_samples) / SAMPLING_RATE_HZ
    movement = error["skew_seconds_per_second"] * seconds
    if error["jitter_wander_seconds"] > 0:
        step_size = error["jitter_wander_seconds"] / np.sqrt(10 * SAMPLING_RATE_HZ)   # wander after 10 s
        steps = np.random.default_rng([error["seed"], segment_index]).normal(0.0, step_size, number_of_samples)
        movement = movement + np.cumsum(steps)
    movement = movement - movement[segment].mean()
    return np.maximum(error["start_seconds"] + movement, 0.0)


def apply_timing_error(head_velocity: np.ndarray, sample_numbers: np.ndarray, lateness_seconds: np.ndarray):
    """Make the head signal late at the given samples: delayed_head(t) = head(t - lateness(t)), by interpolation.

    This is the only place in the project where a known timing error is created, and only the
    head signal changes. Returns (delayed_head_velocity, inside_recording).
    """
    all_samples = np.arange(head_velocity.shape[0])
    source = sample_numbers - lateness_seconds * SAMPLING_RATE_HZ
    inside_recording = (source >= 0) & (source <= all_samples[-1])
    delayed = np.column_stack([np.interp(source, all_samples, head_velocity[:, column])
                               for column in range(head_velocity.shape[1])])
    return delayed, inside_recording


# =============================================================================
# 6. Segments
# =============================================================================

HEAD_CONTEXT_SECONDS = 1.0     # extra head signal beyond the largest searched delay (used by 02 and 03)


def head_margin_samples() -> int:
    """Extra head signal kept on each side of a segment: enough to try every candidate delay,
    plus HEAD_CONTEXT_SECONDS of context."""
    largest_shift = int(np.ceil(max(abs(d) for d in SEARCH_DELAY_RANGE_SECONDS) * SAMPLING_RATE_HZ)) + 1
    return largest_shift + int(HEAD_CONTEXT_SECONDS * SAMPLING_RATE_HZ)


def cut_into_segments(recording: pd.DataFrame, error: dict) -> list:
    """Cut a recording into equal segments and make the head signal late in each one.

    Each segment is a dictionary with:
        participant, trial, segment_index, timing_error_number
        added_delay_seconds        the true lateness, averaged over the segment
        eye_velocity               (samples, 2)
        head_velocity              (samples, 2), already late
        head_velocity_with_margin  the same, plus head_margin_samples() on each side
        usable                     eye tracker confident and inside the recording
        cancellation_valid         moments the reflex equation can use (in condition A: only
                                   inside the calibration exercise)
        learner_moments            moments the learned techniques may use: cancellation_valid in
                                   condition A, every usable moment in condition B
        selected_sample_count      number of cancellation_valid samples
    Segments with fewer than MIN_SELECTED_SECONDS_PER_SEGMENT of cancellation_valid moments are
    skipped, in both conditions, so every technique is tested on the same segments.
    """
    check_settings()
    eye_velocity = recording[["eye_horizontal_velocity", "eye_vertical_velocity"]].to_numpy()
    head_velocity = recording[["head_horizontal_velocity", "head_vertical_velocity"]].to_numpy()
    confident = usable_sample_mask(recording)
    in_calibration_exercise = recording.eye_tracker_calibration_flag.to_numpy() > 0

    samples_per_segment = int(round(SEGMENT_LENGTH_SECONDS * SAMPLING_RATE_HZ))
    margin = head_margin_samples()
    segment_in_window = slice(margin, margin + samples_per_segment)
    min_selected_samples = MIN_SELECTED_SECONDS_PER_SEGMENT * SAMPLING_RATE_HZ
    segments = []
    for segment_index, first in enumerate(range(0, len(recording) - samples_per_segment + 1,
                                                samples_per_segment)):
        piece = slice(first, first + samples_per_segment)
        window = np.clip(np.arange(first - margin, first + samples_per_segment + margin), 0, len(recording) - 1)
        lateness = lateness_in_window(error, len(window), segment_in_window, segment_index)
        delayed_head_in_window, inside_recording = apply_timing_error(head_velocity, window, lateness)
        delayed_head = delayed_head_in_window[segment_in_window]

        usable = confident[piece] & inside_recording[segment_in_window]
        cancellation_valid = usable & cancellation_valid_mask(eye_velocity[piece], delayed_head)
        if CONDITION == "A":
            cancellation_valid &= in_calibration_exercise[piece]
            learner_moments = cancellation_valid
        else:
            learner_moments = cancellation_valid if LEARNERS_USE_EQUATION_MOMENTS else usable
        selected_sample_count = int(cancellation_valid.sum())
        if selected_sample_count < min_selected_samples:
            continue
        segments.append({
            "participant": recording.attrs["participant"], "trial": recording.attrs["trial"],
            "segment_index": segment_index, "timing_error_number": error["number"],
            "added_delay_seconds": float(lateness[segment_in_window].mean()),
            "eye_velocity": eye_velocity[piece], "head_velocity": delayed_head,
            "head_velocity_with_margin": delayed_head_in_window,
            "usable": usable, "cancellation_valid": cancellation_valid,
            "learner_moments": learner_moments,
            "selected_sample_count": selected_sample_count,
        })
    return segments


# =============================================================================
# 7. Participant folds
# =============================================================================

def tuning_split(recordings: pd.DataFrame) -> dict:
    """Participants used to choose the learned techniques' settings: those never held out for testing.

    The last 3 validate; the rest train. Test participants are never used for tuning.
    """
    never_tested = sorted(set(recordings.participant) - set(HELD_OUT_PARTICIPANTS))
    return {"training_participants": never_tested[:-3], "validation_participants": never_tested[-3:]}


def make_participant_folds(recordings: pd.DataFrame) -> list:
    """Leave-one-participant-out folds: each held-out participant is tested by a model trained on the others."""
    participants = sorted(recordings.participant.unique().tolist())
    return [{"fold": fold_number, "test_participants": [held_out],
             "training_participants": [p for p in participants if p != held_out]}
            for fold_number, held_out in enumerate(HELD_OUT_PARTICIPANTS) if held_out in participants]


# =============================================================================
# 8. Saving results
# =============================================================================
# Each notebook writes to results/<notebook name>/<settings>/{figures, tables, for_later_notebooks}/
# The settings folder (e.g. "A__offset__ProcessData__10s") keeps every combination side by side.

def settings_label() -> str:
    check_settings()
    label = f"{CONDITION}__{DESYNC_TYPE}__{DATA_VERSION}__{SEGMENT_LENGTH_SECONDS:g}s"
    if tuple(TRAINING_OFFSET_RANGE_SECONDS) != USUAL_TRAINING_RANGE_SECONDS:
        label += f"__trained_{TRAINING_OFFSET_RANGE_SECONDS[0]:g}-{TRAINING_OFFSET_RANGE_SECONDS[1]:g}s"
    if LEARNERS_USE_EQUATION_MOMENTS and CONDITION == "B":
        label += "__equation_moments"
    return label


def current_settings() -> dict:
    """Recorded alongside every estimate."""
    check_settings()
    return {"condition": CONDITION, "desync_type": DESYNC_TYPE, "data_version": DATA_VERSION,
            "segment_length_seconds": SEGMENT_LENGTH_SECONDS}


def results_path(notebook_name: str, kind: str, file_name: str) -> Path:
    path = RESULTS_FOLDER / notebook_name / settings_label() / kind / file_name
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
    return pd.read_parquet(RESULTS_FOLDER / notebook_name / settings_label() / "for_later_notebooks"
                           / f"{file_name}.parquet")
