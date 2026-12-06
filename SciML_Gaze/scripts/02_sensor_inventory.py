from pathlib import Path
import pandas as pd
import re

rows = []

for archive in ["11673645", "11673717"]:

    root = Path("data/raw") / archive

    for f in sorted(root.rglob("*.mat")):

        match = re.fullmatch(
            r"PrIdx_(\d+)_TrIdx_(\d+)\.mat",
            f.name
        )

        if match:
            rows.append({
                "archive": archive,
                "participant": int(match[1]),
                "trial": int(match[2]),
                "filename": f.name,
                "size_mb": f.stat().st_size / 1e6
            })

df = pd.DataFrame(rows)

labels = pd.read_csv(
    "results/tables/label_file_inventory.csv"
)

label_pairs = set(
    zip(labels.participant, labels.trial)
)

df["has_annotation"] = [
    (p, t) in label_pairs
    for p, t in zip(df.participant, df.trial)
]

for archive, group in df.groupby("archive"):

    print("\n=== ARCHIVE", archive, "===")

    print("Files:", len(group))
    print("Participants:", group.participant.nunique())

    print(
        "Participant IDs:",
        sorted(group.participant.unique().tolist())
    )

    print(
        "Unique recordings:",
        len(group[["participant", "trial"]].drop_duplicates())
    )

    print(
        "Recordings with annotations:",
        group.has_annotation.sum()
    )

    print(
        "Recordings without individual annotation files:",
        (~group.has_annotation).sum()
    )

    print("\nRecordings per participant:")
    print(group.groupby("participant").size())

    print("\nRecordings per trial index:")
    print(group.groupby("trial").size())

    sensor_pairs = set(
        zip(group.participant, group.trial)
    )

    print(
        "\nAnnotated recordings missing sensor data:",
        sorted(label_pairs - sensor_pairs)
    )

a = df[df.archive == "11673645"]
b = df[df.archive == "11673717"]

pairs_a = set(zip(a.participant, a.trial))
pairs_b = set(zip(b.participant, b.trial))

print("\n=== ARCHIVE COMPARISON ===")
print("Shared recordings:", len(pairs_a & pairs_b))
print("Only in A:", sorted(pairs_a - pairs_b))
print("Only in B:", sorted(pairs_b - pairs_a))

df.to_csv(
    "results/tables/sensor_file_inventory.csv",
    index=False
)

print("\nSaved sensor_file_inventory.csv")
