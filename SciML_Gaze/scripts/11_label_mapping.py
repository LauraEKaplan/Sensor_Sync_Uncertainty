from pathlib import Path
from scipy.io import loadmat
from tqdm import tqdm
import numpy as np
import pandas as pd

ROOT = Path("data/raw")
OUT = Path("results/consolidated")

rows = []
processed_rows = []
confidence_rows = []

sensors = {}

for f in tqdm(
    sorted((ROOT / "11673717").glob("*.mat")),
    desc="Processed recordings"
):

    d = loadmat(
        f, simplify_cells=True
    )["ProcessData"]

    p = int(d["PrIdx"])
    tr = int(d["TrIdx"])

    y = np.asarray(
        d["ETG"]["Labels"]
    ).ravel()

    c = np.asarray(
        d["ETG"]["Confidence"]
    ).ravel()

    t = np.asarray(d["T"]).ravel()

    sensors[(p, tr)] = (y, c, t)

    valid = (
        np.isfinite(c)
        & (c >= 0.3)
        & (c <= 1)
    )

    for label in np.unique(y):

        mask = y == label

        processed_rows.append({
            "participant": p,
            "trial": tr,
            "label": int(label),
            "total_samples": int(mask.sum()),
            "valid_samples": int((mask & valid).sum())
        })

    invalid = (
        ~np.isfinite(c)
        | (c < 0)
        | (c > 1)
    )

    for idx in np.flatnonzero(invalid):

        confidence_rows.append({
            "participant": p,
            "trial": tr,
            "sample_index": int(idx),
            "time_sec": t[idx],
            "confidence": c[idx]
        })

for f in tqdm(
    sorted((ROOT / "LabelData").glob("*.mat")),
    desc="Individual annotations"
):

    d = loadmat(
        f, simplify_cells=True
    )["LabelData"]

    p = int(d["PrIdx"])
    tr = int(d["TrIdx"])
    lab = int(d["LbrIdx"])

    individual = np.asarray(
        d["Labels"]
    ).ravel()

    t = np.asarray(d["T"]).ravel()

    processed, c, st = sensors[(p, tr)]

    assert np.array_equal(t, st)
    assert len(individual) == len(processed)

    valid = (
        np.isfinite(c)
        & (c >= 0.3)
        & (c <= 1)
    )

    for subset, mask in [
        ("all", np.ones(len(t), dtype=bool)),
        ("confidence_filtered", valid)
    ]:

        pairs, counts = np.unique(
            np.column_stack([
                individual[mask],
                processed[mask]
            ]),
            axis=0,
            return_counts=True
        )

        for pair, count in zip(pairs, counts):

            rows.append({
                "participant": p,
                "trial": tr,
                "labeller": lab,
                "subset": subset,
                "individual_label": int(pair[0]),
                "processed_label": int(pair[1]),
                "n_samples": int(count)
            })

comparison = pd.DataFrame(rows)
processed = pd.DataFrame(processed_rows)
invalid = pd.DataFrame(confidence_rows)

comparison.to_csv(
    OUT / "11_label_mapping_comparison.csv",
    index=False
)

processed.to_csv(
    OUT / "12_processed_label_coverage.csv",
    index=False
)

invalid.to_csv(
    OUT / "13_invalid_confidence_samples.csv",
    index=False
)

for subset, g in comparison.groupby("subset"):

    matrix = g.pivot_table(
        index="individual_label",
        columns="processed_label",
        values="n_samples",
        aggfunc="sum",
        fill_value=0
    )

    percentages = matrix.div(
        matrix.sum(axis=1),
        axis=0
    ) * 100

    print("\n=== LABEL CROSS-TABULATION ===")
    print("Subset:", subset)
    print(matrix.to_string())

    print("\n=== ROW PERCENTAGES ===")
    print(percentages.round(2).to_string())

    percentages.to_csv(
        OUT / f"label_mapping_{subset}.csv"
    )

print("\n=== PROCESSED LABEL COVERAGE ===")

summary = processed.groupby("label").agg(
    total_samples=("total_samples", "sum"),
    valid_samples=("valid_samples", "sum"),
    recordings=("trial", "size")
)

summary["valid_pct"] = (
    100 * summary.valid_samples
    / summary.total_samples
)

print(summary.to_string())

print("\n=== INVALID CONFIDENCE VALUES ===")
print(invalid.to_string(index=False))

print("\nLabel mapping analysis complete.")
