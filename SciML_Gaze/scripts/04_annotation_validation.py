from pathlib import Path
from itertools import combinations
from scipy.io import loadmat
from sklearn.metrics import cohen_kappa_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

# Provisional reference archive.
# Official cleaned archive identity remains unverified.
SENSOR_ROOT = ROOT / "11673717"

alignment = []
agreement = []
groups = {}

files = sorted(
    (ROOT / "LabelData").rglob("*.mat")
)

for f in files:

    d = loadmat(
        f, simplify_cells=True
    )["LabelData"]

    p = int(d["PrIdx"])
    tr = int(d["TrIdx"])
    lab = int(d["LbrIdx"])

    t = np.asarray(d["T"]).ravel()
    y = np.asarray(d["Labels"]).ravel()

    groups.setdefault((p, tr), []).append({
        "labeller": lab,
        "t": t,
        "y": y
    })

    sensor_file = (
        SENSOR_ROOT / f"PrIdx_{p}_TrIdx_{tr}.mat"
    )

    sensor = loadmat(
        sensor_file, simplify_cells=True
    )["ProcessData"]

    st = np.asarray(sensor["T"]).ravel()

    same_length = len(t) == len(st)

    row = {
        "participant": p,
        "trial": tr,
        "labeller": lab,
        "annotation_samples": len(t),
        "sensor_samples": len(st),
        "same_length": same_length,
        "exact_timestamp_match": False,
        "timestamp_match_1us": False,
        "max_timestamp_error_sec": np.nan,
        "mean_timestamp_error_sec": np.nan
    }

    if same_length:

        error = np.abs(t - st)

        row.update({
            "exact_timestamp_match": np.array_equal(t, st),
            "timestamp_match_1us": np.allclose(
                t, st, atol=1e-6, rtol=0
            ),
            "max_timestamp_error_sec": np.max(error),
            "mean_timestamp_error_sec": np.mean(error)
        })

    alignment.append(row)

# Pairwise inter-annotator agreement

for (p, tr), annotations in groups.items():

    for a, b in combinations(annotations, 2):

        same_t = (
            len(a["t"]) == len(b["t"])
            and np.allclose(
                a["t"], b["t"],
                atol=1e-6, rtol=0
            )
        )

        row = {
            "participant": p,
            "trial": tr,
            "labeller_a": a["labeller"],
            "labeller_b": b["labeller"],
            "timeline_match": same_t
        }

        if not same_t:
            agreement.append(row)
            continue

        ya = a["y"]
        yb = b["y"]

        # Label 0 is provisionally treated as unlabelled.
        jointly_labelled = (ya != 0) & (yb != 0)

        n_joint = int(jointly_labelled.sum())

        row.update({
            "total_samples": len(ya),
            "jointly_labelled_samples": n_joint,
            "joint_coverage_pct": (
                100 * jointly_labelled.mean()
            ),
            "agreement_all_pct": (
                100 * np.mean(ya == yb)
            ),
            "kappa_all": cohen_kappa_score(ya, yb)
        })

        if n_joint > 0:

            aa = ya[jointly_labelled]
            bb = yb[jointly_labelled]

            row["agreement_labelled_pct"] = (
                100 * np.mean(aa == bb)
            )

            if len(np.unique(np.r_[aa, bb])) > 1:
                row["kappa_labelled"] = (
                    cohen_kappa_score(aa, bb)
                )
            else:
                row["kappa_labelled"] = np.nan

        agreement.append(row)

align = pd.DataFrame(alignment)
agree = pd.DataFrame(agreement)

align.to_csv(
    TABLES / "annotation_sensor_alignment.csv",
    index=False
)

agree.to_csv(
    TABLES / "inter_annotator_agreement.csv",
    index=False
)

print("\n=== ANNOTATION-SENSOR ALIGNMENT ===")

print("Annotation files:", len(align))

print(
    "Matching sample counts:",
    align.same_length.sum()
)

print(
    "Exact timestamp matches:",
    align.exact_timestamp_match.sum()
)

print(
    "Timestamp matches within 1 microsecond:",
    align.timestamp_match_1us.sum()
)

print(
    "Maximum timestamp error:",
    align.max_timestamp_error_sec.max()
)

print("\nNonmatching timelines:")

print(
    align.loc[
        ~align.timestamp_match_1us
    ].to_string(index=False)
)

print("\n=== INTER-ANNOTATOR AGREEMENT ===")

print("Total annotation pairs:", len(agree))

print(
    "Matching annotation timelines:",
    agree.timeline_match.sum()
)

print(agree.to_string(index=False))

cols = [
    "joint_coverage_pct",
    "agreement_all_pct",
    "agreement_labelled_pct",
    "kappa_all",
    "kappa_labelled"
]

available = [c for c in cols if c in agree]

print("\nPair-level descriptive statistics:")
print(agree[available].describe().to_string())

# Aggregate within recordings to reduce
# overrepresentation of recordings with many annotators.

if "kappa_labelled" in agree:

    recording_agreement = (
        agree.groupby(["participant", "trial"])[available]
        .mean()
        .reset_index()
    )

    recording_agreement.to_csv(
        TABLES / "recording_level_agreement.csv",
        index=False
    )

    print("\nRecording-level agreement:")
    print(recording_agreement.to_string(index=False))

    print("\nRecording-level descriptive statistics:")
    print(
        recording_agreement[available]
        .describe().to_string()
    )

    valid = agree.kappa_labelled.dropna()

    if len(valid):

        plt.figure(figsize=(8, 5))
        plt.hist(valid, bins=10, edgecolor="black")
        plt.xlabel("Cohen's kappa")
        plt.ylabel("Annotator pairs")
        plt.title("Inter-Annotator Agreement")
        plt.tight_layout()

        plt.savefig(
            FIGURES / "14_inter_annotator_agreement.png",
            dpi=300
        )

        plt.close()

print("\nAnnotation validation complete.")
