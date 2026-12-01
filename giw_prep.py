"""
giw_prep.py — shared preprocessing for the Sensor_Sync_Uncertainty project.

Every notebook imports this module so that all experiments use the SAME
loading, label handling, offset injection, segments, splits and metrics.

Sections (in data-processing order)
-----------------------------------
    P0  Config            constants, paths, grids, seeds, conventions
    P1  Load              .mat files -> tidy per-sample tables
    P2  Labels            consolidate multiple labellers
    P3  Clean / masks     validity and VOR-sample masks
    P4  Cache             write / read compact per-trial files
    P5  Offset injection  the single source of tau_true
    P6  Windows/segments  sync-estimation segments; classifier windows (TODO)
    P7  Splits            participant-level folds
    P8  Metrics           offset-estimation and classification metrics
    P9  Shared model      gaze-event CNN used by notebooks 02 and 03 (TODO)
    P10 Results I/O       figures, tables and handoff files

Status: minimal working version for notebook 01. Values marked "provisional"
are first-pass choices to be confirmed in notebook 00.
`CONCERN Cn` tags point to the README's "Open questions" section.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# P0  Config
# =============================================================================
# One place for every constant. Notebooks read these; they never redefine them.

# --- P0.1 Paths -------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get(
    "GIW_DATA_ROOT",
    r"C:\Users\Jumbo\Documents\Courses\2026 Fall\CS 152 - Scientific ML\Final Project\Gaze-in-Wild",
))
DATA_VARIANT = "raw"   # "raw" -> ProcessData/, "cleaned" -> ProcessData_cleaned/   (provisional)
LABEL_DIR = DATA_ROOT / "LabelData"
CACHE_DIR = REPO_ROOT / "cache"
RESULTS_DIR = REPO_ROOT / "results"

# --- P0.2 Signal constants ----------------------------------------------------
SR = 300              # Hz, sampling rate of the processed files
CONF_MIN = 0.3        # eye-tracker confidence threshold (Kothari et al. 2020)

# Columns of the tidy per-sample table (velocities in deg/s).
SIGNAL_COLS = ["t", "eye_az", "eye_el", "head_az", "head_el", "confidence", "calib_flag"]

# --- P0.3 Labels --------------------------------------------------------------
LABEL_MAP = None      # raw label code -> class name   (set by 00; codes not yet verified)
CLASSES = None        # ordered class names used by the classifiers (set by 00)
LABEL_MODE = "weighted"   # "weighted" (1/N per labeller, as in the paper) or "priority"

# --- P0.4 VOR sample selection (label-free; provisional) -----------------------
VOR_HEAD_MIN = 10.0   # deg/s: head must be moving
VOR_EYE_MAX = 120.0   # deg/s: excludes saccades

# --- P0.4 Windows and segments --------------------------------------------------
WIN_LEN = None        # samples per classifier window   (set by 00)
WIN_STEP = None       # stride between windows          (set by 00)
SEG_LEN = 30 * SR     # samples per sync-estimation segment (provisional: 30 s)   # CONCERN C3
SEG_MIN_VOR = 2 * SR  # a segment needs at least this many VOR samples to be used

# --- P0.5 Offset grids (tau, in seconds) ------------------------------------------
# Sign convention: tau > 0 means the head stream LAGS the eye stream, i.e.
#     observed_head(t) = true_head(t - tau)
# so Eq. 1 becomes  eye(t) ≈ -g * observed_head(t + tau).
TAU_TRAIN = (-0.10, 0.10)                          # provisional   # CONCERN C6
TAU_OOD = [-0.30, -0.20, -0.15, 0.15, 0.20, 0.30]  # provisional   # CONCERN C6
TAU_SWEEP = None                                   # evaluation grid for 02 / 03 (set by 00)
TAU_SEARCH = (-0.40, 0.40)    # range every estimator searches over
TAU_SEARCH_STEP = 1.0 / SR    # one sample (3.3 ms); sub-sample refinement by parabola

# --- P0.6 Splits and seeds ----------------------------------------------------------
HOLDOUTS = [1, 2, 3, 6, 8, 9, 12, 16, 17, 22]   # leave-one-subject-out, as in Kothari et al. 2020
SEEDS = [0, 1, 2]                               # TODO: confirm number of repeats


# =============================================================================
# P1  Load
# =============================================================================

_TRIAL_RE = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)\.mat$")
_LABEL_RE = re.compile(r"PrIdx_(\d+)_TrIdx_(\d+)_Lbr_(\d+)\.mat$")


def _process_dir() -> Path:
    return DATA_ROOT / {"raw": "ProcessData", "cleaned": "ProcessData_cleaned"}[DATA_VARIANT]


def list_trials(labelled_only: bool = False) -> pd.DataFrame:
    """Inventory of available trials.

    Returns one row per (participant, trial) with columns:
        participant, trial, has_labels, labellers
    """
    labellers = {}
    for f in LABEL_DIR.glob("*.mat"):
        m = _LABEL_RE.search(f.name)
        if m:
            p, t, l = map(int, m.groups())
            labellers.setdefault((p, t), []).append(l)

    rows = []
    for f in _process_dir().glob("*.mat"):
        m = _TRIAL_RE.search(f.name)
        if m:
            p, t = map(int, m.groups())
            lbr = sorted(labellers.get((p, t), []))
            rows.append({"participant": p, "trial": t, "has_labels": bool(lbr), "labellers": lbr})

    df = pd.DataFrame(rows).sort_values(["participant", "trial"]).reset_index(drop=True)
    return df[df.has_labels].reset_index(drop=True) if labelled_only else df


def load_trial(participant: int, trial: int) -> pd.DataFrame:
    """Load one trial's signals into a tidy per-sample table.

    Columns: SIGNAL_COLS (velocities in deg/s).
    Trial-level metadata goes in df.attrs: participant, trial, etg_toff (authors' offset, s).
    """
    from scipy.io import loadmat

    path = _process_dir() / f"PrIdx_{participant}_TrIdx_{trial}.mat"
    pdata = loadmat(path, squeeze_me=True, struct_as_record=False)["ProcessData"]
    df = pd.DataFrame({
        "t": pdata.T,
        "eye_az": pdata.ETG.Az_Vel,     # eye-in-head angular velocity
        "eye_el": pdata.ETG.El_Vel,
        "head_az": pdata.IMU.Az_Vel,    # head angular velocity
        "head_el": pdata.IMU.El_Vel,
        "confidence": pdata.ETG.Confidence,
        "calib_flag": pdata.calib_flag,
    }).astype("float64")
    df.attrs = {"participant": participant, "trial": trial, "etg_toff": float(pdata.ETG_toff)}
    return df


def load_labels(participant: int, trial: int) -> pd.DataFrame:
    """Load every labeller's labels for one trial.

    Long format, one row per (sample, labeller): sample, labeller, label
    """
    from scipy.io import loadmat

    frames = []
    for f in sorted(LABEL_DIR.glob(f"PrIdx_{participant}_TrIdx_{trial}_Lbr_*.mat")):
        labeller = int(_LABEL_RE.search(f.name).group(3))
        labels = loadmat(f, squeeze_me=True, struct_as_record=False)["LabelData"].Labels
        frames.append(pd.DataFrame({"sample": np.arange(len(labels)),
                                    "labeller": labeller, "label": labels.astype(int)}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["sample", "labeller", "label"])


# =============================================================================
# P2  Labels
# =============================================================================

def consolidate_labels(labels: pd.DataFrame, mode: str = LABEL_MODE) -> pd.DataFrame:
    """Turn multi-labeller labels into training targets.

    mode="weighted": keep every labeller's row; weight = 1/N for a sample
                     labelled by N labellers (Kothari et al. 2020).
    mode="priority": keep one labeller per trial (lowest labeller id, provisional rule).

    Returns columns: sample, labeller, label, weight
    """
    df = labels[labels.label != 0].copy()          # 0 = unlabelled
    if mode == "priority":
        df = df[df.labeller == df.labeller.min()]
    df["weight"] = 1.0 / df.groupby("sample").labeller.transform("count")
    # TODO: map raw codes to classes once LABEL_MAP is set by 00
    return df.reset_index(drop=True)


# =============================================================================
# P3  Clean / masks
# =============================================================================

def valid_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean per-sample mask: True where a sample is usable.

    Excludes low eye-tracker confidence (< CONF_MIN) and non-finite values.
    Edge samples invalidated by an offset shift are handled in P5.
    """
    vel = df[["eye_az", "eye_el", "head_az", "head_el"]].to_numpy()
    return (df.confidence.to_numpy() >= CONF_MIN) & np.isfinite(vel).all(axis=1)


def vor_mask(eye: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Label-free selector of samples where the VOR model (Eq. 1) should hold.

    eye, head: arrays of shape (n, 2) holding (az, el) velocities in deg/s.
    Uses the eye signal and the *observed (shifted)* head signal only —
    no hand labels and no GIW_Vel.   # CONCERN C3

    Provisional rule: head is moving and the eye is not in a saccade.
    """
    head_speed = np.hypot(head[:, 0], head[:, 1])
    eye_speed = np.hypot(eye[:, 0], eye[:, 1])
    return (head_speed > VOR_HEAD_MIN) & (eye_speed < VOR_EYE_MAX)


# =============================================================================
# P4  Cache
# =============================================================================

def _cache_path(participant: int, trial: int) -> Path:
    return CACHE_DIR / DATA_VARIANT / f"P{participant:02d}_T{trial}.parquet"


def build_cache(trials: pd.DataFrame | None = None, overwrite: bool = False) -> pd.DataFrame:
    """Write one compact per-trial parquet file to CACHE_DIR plus a manifest.

    trials: subset of list_trials() to cache (default: all).
    Returns the manifest table (one row per trial, with n_samples and etg_toff).
    """
    from tqdm.auto import tqdm

    trials = list_trials() if trials is None else trials
    rows = []
    for _, r in tqdm(trials.iterrows(), total=len(trials), desc="cache"):
        path = _cache_path(r.participant, r.trial)
        if overwrite or not path.exists():
            df = load_trial(r.participant, r.trial)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
            meta = df.attrs
        else:
            df = pd.read_parquet(path)
            meta = _read_meta(path)
        rows.append({**r.to_dict(), "n_samples": len(df), "etg_toff": meta["etg_toff"]})
        _write_meta(path, {"etg_toff": meta["etg_toff"]})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(CACHE_DIR / DATA_VARIANT / "manifest.csv", index=False)
    return manifest


def _write_meta(path: Path, meta: dict) -> None:
    path.with_suffix(".json").write_text(json.dumps(meta))


def _read_meta(path: Path) -> dict:
    return json.loads(path.with_suffix(".json").read_text())


def read_cached_trial(participant: int, trial: int) -> pd.DataFrame:
    """Read one trial from CACHE_DIR (fast path used by notebooks 01-03).

    Builds the cache entry on first use.
    """
    path = _cache_path(participant, trial)
    if not path.exists():
        build_cache(pd.DataFrame([{"participant": participant, "trial": trial,
                                   "has_labels": False, "labellers": []}]))
    df = pd.read_parquet(path)
    df.attrs = {"participant": participant, "trial": trial, **_read_meta(path)}
    return df


# =============================================================================
# P5  Offset injection  — the single source of tau_true
# =============================================================================

def inject_offset(head: np.ndarray, tau: float, sr: int = SR):
    """Shift the head stream by tau seconds (sub-sample, linear interpolation).

    Convention (P0.5): observed_head(t) = head(t - tau); tau > 0 = head lags.
    Applied to the CONTINUOUS trial, before segments/windows are cut.   # CONCERN C1
    Only the head stream is shifted; the eye stream is never touched.

    head: (n,) or (n, k) array sampled at `sr`.
    Returns (shifted_head, edge_valid) where edge_valid marks samples whose
    source time lies inside the recording.
    """
    head = np.asarray(head, dtype=float)
    n = head.shape[0]
    idx = np.arange(n)
    src = idx - tau * sr                       # fractional source index
    edge_valid = (src >= 0) & (src <= n - 1)
    if head.ndim == 1:
        return np.interp(src, idx, head), edge_valid
    shifted = np.column_stack([np.interp(src, idx, head[:, k]) for k in range(head.shape[1])])
    return shifted, edge_valid


# =============================================================================
# P6  Windows and segments
# =============================================================================

def make_segments(df: pd.DataFrame, tau: float, seg_len: int = SEG_LEN) -> list:
    """Shift the head stream by tau, then cut the trial into sync-estimation segments.

    Each segment is a dict with:
        participant, trial, segment, tau_true, eye (n,2), head (n,2) [observed],
        valid (n,) = confident & finite & inside the recording after the shift,
        mask (n,)  = valid & VOR,  n_vor
    Segments with fewer than SEG_MIN_VOR VOR samples are dropped.
    """
    eye = df[["eye_az", "eye_el"]].to_numpy()
    head_obs, edge_valid = inject_offset(df[["head_az", "head_el"]].to_numpy(), tau)   # shift first  # CONCERN C1
    valid = valid_mask(df) & edge_valid
    mask = valid & vor_mask(eye, head_obs)

    segments = []
    for k, start in enumerate(range(0, len(df) - seg_len + 1, seg_len)):
        sl = slice(start, start + seg_len)
        n_vor = int(mask[sl].sum())
        if n_vor >= SEG_MIN_VOR:
            segments.append({
                "participant": df.attrs["participant"], "trial": df.attrs["trial"],
                "segment": k, "tau_true": tau,
                "eye": eye[sl], "head": head_obs[sl], "valid": valid[sl], "mask": mask[sl],
                "n_vor": n_vor,
            })
    return segments


def make_windows(manifest: pd.DataFrame) -> pd.DataFrame:
    """Build the classifier window INDEX table (no signal arrays).   # CONCERN C1

    Columns (planned): window_id, participant, trial, task, start, end,
        segment, label, weight, valid
    """
    # TODO (needed for 02 / 03)
    raise NotImplementedError


def get_window_arrays(windows: pd.DataFrame, tau: float = 0.0, channels: str = "eye+head"):
    """Materialise classifier inputs for the given windows at offset tau.

    Returns (X, y, weight).
    """
    # TODO (needed for 02 / 03)
    raise NotImplementedError


# =============================================================================
# P7  Splits
# =============================================================================

def make_splits(manifest: pd.DataFrame) -> list:
    """Leave-one-subject-out folds over HOLDOUTS.

    Each fold: {"fold": k, "test": [p], "train": [...]}.
    Participants that are never held out (including unlabelled ones) are
    always in "train" (usable by 01).   # CONCERN C5
    Validation splits inside "train" are left to each notebook (TODO).
    """
    participants = sorted(manifest.participant.unique().tolist())
    return [{"fold": k, "test": [p], "train": [q for q in participants if q != p]}
            for k, p in enumerate(HOLDOUTS) if p in participants]


# =============================================================================
# P8  Metrics
# =============================================================================

# --- P8.1 Offset estimation (notebook 01) ------------------------------------

def _z(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2))


def offset_error(tau_hat, tau_true) -> dict:
    """Bias, MAE and RMSE of offset estimates (seconds)."""
    err = np.asarray(tau_hat) - np.asarray(tau_true)
    return {"bias": float(np.mean(err)), "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2)))}


def interval_coverage(tau_hat, sigma, tau_true, level: float = 0.95) -> float:
    """Fraction of true offsets inside the Gaussian interval tau_hat ± z·sigma."""
    half = _z(level) * np.asarray(sigma)
    return float(np.mean(np.abs(np.asarray(tau_hat) - np.asarray(tau_true)) <= half))


def interval_width(sigma, level: float = 0.95) -> float:
    """Mean width (seconds) of the stated interval."""
    return float(np.mean(2 * _z(level) * np.asarray(sigma)))


def reliability_curve(tau_hat, sigma, tau_true, levels=None) -> pd.DataFrame:
    """Observed vs. nominal coverage over a range of interval levels."""
    levels = np.linspace(0.1, 0.95, 18) if levels is None else levels
    return pd.DataFrame({"nominal": levels,
                         "observed": [interval_coverage(tau_hat, sigma, tau_true, lv) for lv in levels]})


# --- P8.2 Classification (notebooks 02, 03) -------------------------------------

def classification_metrics(y_true, y_pred, weight=None) -> dict:
    """Cohen's kappa (as in the paper), macro-F1 and per-class F1."""
    from sklearn.metrics import cohen_kappa_score, f1_score
    return {"kappa": cohen_kappa_score(y_true, y_pred, sample_weight=weight),
            "macro_f1": f1_score(y_true, y_pred, average="macro", sample_weight=weight),
            "per_class_f1": f1_score(y_true, y_pred, average=None, sample_weight=weight)}


# =============================================================================
# P9  Shared model — gaze-event CNN (notebooks 02 and 03)
# =============================================================================

def build_gaze_event_cnn(in_channels: int, n_classes: int):
    """Return the shared 1-D CNN classifier (torch.nn.Module)."""
    # TODO (needed for 02 / 03)
    raise NotImplementedError


def train_classifier(model, train_data, val_data, seed: int, **kwargs):
    """Shared training loop (weighted loss, early stopping). Returns the trained model."""
    # TODO (needed for 02 / 03)
    raise NotImplementedError


# =============================================================================
# P10 Results I/O
# =============================================================================

def results_path(notebook: str, kind: str, name: str) -> Path:
    """results/<notebook>/<kind>/<name>, e.g. ("01_sync", "handoff", "sync_estimates.parquet")."""
    path = RESULTS_DIR / notebook / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_fig(fig, notebook: str, name: str) -> Path:
    """Save a figure to results/<notebook>/figures/<name>.png."""
    path = results_path(notebook, "figures", f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_table(df: pd.DataFrame, notebook: str, name: str) -> Path:
    """Save a table to results/<notebook>/tables/<name>.csv."""
    path = results_path(notebook, "tables", f"{name}.csv")
    df.to_csv(path, index=False)
    return path


def save_handoff(obj, notebook: str, name: str) -> Path:
    """Write a file that a later notebook will read (parquet for tables, json otherwise)."""
    path = results_path(notebook, "handoff", name)
    if name.endswith(".parquet"):
        obj.to_parquet(path, index=False)
    else:
        path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def load_handoff(notebook: str, name: str):
    """Read a handoff file written by an earlier notebook."""
    path = RESULTS_DIR / notebook / "handoff" / name
    return pd.read_parquet(path) if name.endswith(".parquet") else json.loads(path.read_text())
