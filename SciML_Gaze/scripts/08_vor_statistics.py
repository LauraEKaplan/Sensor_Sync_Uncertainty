from pathlib import Path
from scipy.io import loadmat
from sklearn.linear_model import HuberRegressor
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

ARCHIVES = ["11673645", "11673717"]
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]

MIN_SAMPLES = 300

lags = pd.read_csv(
    TABLES / "baseline_lag_estimates.csv"
)

lags["archive"] = lags["archive"].astype(str)

lag_lookup = {
    (
        row.archive,
        row.participant,
        row.trial,
        row.axis,
        row.subset
    ): (
        int(row.best_lag_samples),
        bool(row.peak_at_boundary)
    )
    for row in lags.itertuples()
}

rows = []

def metrics(y, pred):

    residual = y - pred

    denominator = np.sum(
        (y - y.mean()) ** 2
    )

    r2 = (
        1 - np.sum(residual ** 2) / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "rmse": np.sqrt(
            np.mean(residual ** 2)
        ),
        "mae": np.mean(
            np.abs(residual)
        ),
        "median_abs_residual": np.median(
            np.abs(residual)
        ),
        "residual_mean": np.mean(residual),
        "residual_std": np.std(residual),
        "residual_p95_abs": np.percentile(
            np.abs(residual), 95
        ),
        "r2": r2
    }

def fit_models(x, y):

    if len(x) < MIN_SAMPLES:
        return []

    if np.std(x) < 1e-10:
        return []

    output = []

    # Fixed unit-gain model

    output.append({
        "model": "fixed_gain",
        "gain": 1.0,
        "intercept": 0.0,
        **metrics(y, x)
    })

    # Ordinary least squares

    X = np.column_stack([
        x, np.ones(len(x))
    ])

    gain, intercept = np.linalg.lstsq(
        X, y, rcond=None
    )[0]

    pred = gain * x + intercept

    output.append({
        "model": "ols",
        "gain": gain,
        "intercept": intercept,
        **metrics(y, pred)
    })

    # Robust regression
    # Deterministic subsampling for efficiency

    if len(x) > 10000:

        rng = np.random.default_rng(42)

        idx = rng.choice(
            len(x),
            size=10000,
            replace=False
        )

    else:

        idx = np.arange(len(x))

    try:

        model = HuberRegressor(
            epsilon=1.35,
            alpha=0.0,
            max_iter=500
        )

        model.fit(
            x[idx].reshape(-1, 1),
            y[idx]
        )

        pred = model.predict(
            x.reshape(-1, 1)
        )

        output.append({
            "model": "huber",
            "gain": model.coef_[0],
            "intercept": model.intercept_,
            **metrics(y, pred)
        })

    except Exception as exc:

        print("Huber fitting error:", exc)

    return output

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
            d["ETG"]["Confidence"]
        ).ravel()

        labels = np.asarray(
            d["ETG"]["Labels"]
        ).ravel()

        confidence_valid = (
            np.isfinite(c)
            & (c >= 0)
            & (c <= 1)
        )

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

        subsets = {}

        for threshold in THRESHOLDS:

            subsets[f"confidence_{threshold}"] = (
                confidence_valid
                & (c >= threshold)
            )

        for label in np.unique(labels):

            subsets[f"label_{int(label)}"] = (
                confidence_valid
                & (c >= 0.3)
                & (labels == label)
            )

        for axis, (eye, head) in signals.items():

            n = len(eye)

            for subset, mask in subsets.items():

                key = (
                    archive, p, tr, axis, subset
                )

                if key not in lag_lookup:
                    continue

                best_lag, boundary = lag_lookup[key]

                # Construct a common set of eye indices
                # valid for both zero and fitted lag.

                eye_idx = np.arange(n)
                head_idx = eye_idx - best_lag

                inside = (
                    (head_idx >= 0)
                    & (head_idx < n)
                )

                ei = eye_idx[inside]
                hi = head_idx[inside]

                valid = (
                    mask[ei]
                    & np.isfinite(eye[ei])
                    & np.isfinite(head[ei])
                    & np.isfinite(head[hi])
                )

                if subset.startswith("label_"):

                    label = int(
                        subset.split("_")[1]
                    )

                    valid &= labels[hi] == label

                ei = ei[valid]
                hi = hi[valid]

                if len(ei) < MIN_SAMPLES:
                    continue

                y = eye[ei]

                for alignment, x, k in [
                    ("zero_lag", -head[ei], 0),
                    ("fitted_lag", -head[hi], best_lag)
                ]:

                    for result in fit_models(x, y):

                        rows.append({
                            "archive": archive,
                            "participant": p,
                            "trial": tr,
                            "axis": axis,
                            "subset": subset,
                            "alignment": alignment,
                            "lag_samples": k,
                            "lag_ms": k * dt * 1000,
                            "fitted_peak_at_boundary":
                                boundary,
                            "n_samples": len(y),
                            **result
                        })

df = pd.DataFrame(rows)

df.to_csv(
    TABLES / "vor_gain_residual_statistics.csv",
    index=False
)

summary = (
    df.groupby([
        "archive",
        "axis",
        "subset",
        "alignment",
        "model"
    ])
    .agg(
        recordings=("gain", "count"),
        median_gain=("gain", "median"),
        mean_gain=("gain", "mean"),
        sd_gain=("gain", "std"),
        median_rmse=("rmse", "median"),
        median_mae=("mae", "median"),
        median_r2=("r2", "median"),
        median_residual_std=(
            "residual_std", "median"
        )
    )
    .reset_index()
)

summary.to_csv(
    TABLES / "vor_gain_summary.csv",
    index=False
)

print("\n=== PRIMARY VOR MODEL RESULTS ===")

print(
    summary[
        summary.subset == "confidence_0.3"
    ].to_string(index=False)
)

print("\n=== GAIN CONFIDENCE SENSITIVITY ===")

print(
    summary[
        summary.subset.str.startswith("confidence_")
        & (summary.model == "huber")
    ].to_string(index=False)
)

print("\n=== LABEL-SPECIFIC GAIN ===")

print(
    summary[
        summary.subset.str.startswith("label_")
        & (summary.model == "huber")
    ].to_string(index=False)
)

# Paired residual improvement

paired = df.pivot(
    index=[
        "archive",
        "participant",
        "trial",
        "axis",
        "subset",
        "model"
    ],
    columns="alignment",
    values="rmse"
).reset_index()

paired["rmse_reduction_pct"] = (
    100
    * (paired.zero_lag - paired.fitted_lag)
    / paired.zero_lag.replace(0, np.nan)
)

paired.to_csv(
    TABLES / "vor_alignment_improvement.csv",
    index=False
)

print("\n=== RMSE IMPROVEMENT FROM LAG FITTING ===")

print(
    paired.groupby([
        "archive", "axis", "subset", "model"
    ])["rmse_reduction_pct"]
    .median()
    .to_string()
)

# Participant-level gain

participant = (
    df.groupby([
        "archive",
        "participant",
        "axis",
        "subset",
        "alignment",
        "model"
    ])[["gain", "rmse", "mae", "r2"]]
    .median()
    .reset_index()
)

participant.to_csv(
    TABLES / "participant_vor_statistics.csv",
    index=False
)

# Figure 22: gain versus confidence

for archive in ARCHIVES:

    for axis in ["azimuth", "elevation"]:

        plt.figure(figsize=(9, 5))

        for model in ["ols", "huber"]:

            for alignment in [
                "zero_lag", "fitted_lag"
            ]:

                g = summary[
                    (summary.archive == archive)
                    & (summary.axis == axis)
                    & (summary.model == model)
                    & (summary.alignment == alignment)
                    & summary.subset.str.startswith(
                        "confidence_"
                    )
                ].copy()

                g["threshold"] = (
                    g.subset.str.split("_")
                    .str[-1].astype(float)
                )

                g = g.sort_values("threshold")

                plt.plot(
                    g.threshold,
                    g.median_gain,
                    marker="o",
                    label=f"{model}: {alignment}"
                )

        plt.axhline(
            1, linestyle="--", color="gray"
        )

        plt.xlabel("Confidence threshold")
        plt.ylabel("Median effective gain")
        plt.title(f"{archive}: {axis}")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURES /
            f"22_gain_{archive}_{axis}.png",
            dpi=300
        )

        plt.close()

# Figure 23: residual distributions

for archive in ARCHIVES:

    g = df[
        (df.archive == archive)
        & (df.subset == "confidence_0.3")
        & (df.alignment == "fitted_lag")
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    data = []
    names = []

    for axis in ["azimuth", "elevation"]:

        for model in [
            "fixed_gain", "ols", "huber"
        ]:

            data.append(
                g.loc[
                    (g.axis == axis)
                    & (g.model == model),
                    "rmse"
                ].dropna().values
            )

            names.append(f"{axis}\n{model}")

    ax.boxplot(data)

    ax.set_xticks(range(1, len(names)+1))
    ax.set_xticklabels(names)

    ax.set_ylabel("Residual RMSE (native units)")
    ax.set_title(f"Physics Model Residuals: {archive}")

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        f"23_vor_residuals_{archive}.png",
        dpi=300
    )

    plt.close()

print("\nAll VOR statistics saved.")
