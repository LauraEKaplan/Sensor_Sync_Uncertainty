# Sensor_Sync_Uncertainty

**Laura Kaplan · Samhita Mallavarapu**
CS 152 Scientific ML · Final Project · Professor Abani K. Patra

## Measuring and Mitigating Multimodal Sensor Synchronization Uncertainty

Wearable sensors rarely tick in perfect lockstep. When eye-tracking and head-motion
streams drift apart by even a fraction of a second, models that combine them can
quietly get worse.

We study this with the [Gaze-in-Wild](https://doi.org/10.1038/s41598-020-59251-5)
dataset. During a steady fixation, the eyes counter-rotate against the head
(the vestibulo-ocular reflex), so eye and head velocities cancel only when the two
streams are aligned. That gives us a physical handle on timing.

We ask three questions:

1. **Can we estimate the offset between streams, with trustworthy error bars?**
2. **How much misalignment does it take before head motion stops helping gaze-event classification?**
3. **If a classifier knows how uncertain the sync is, can it recover the lost accuracy?**

> 🚧 Work in progress: the structure is in place and we are filling in each section.

## What's here

| File | What it does |
|---|---|
| `giw_prep.py` | Our shared toolkit: loading, labels, offset injection, windows, splits, metrics |
| `00_data_audit_stats.ipynb` | A first look at the data: quality checks and summary statistics |
| `01_sync_estimation_uq.ipynb` | Question 1: estimating offsets and their uncertainty |
| `02_misalignment_impact_gp.ipynb` | Question 2: how misalignment affects classification |
| `03_uncertainty_aware_fusion.ipynb` | Question 3: uncertainty-aware fusion, plus a wrap-up of all results |

The notebooks run in order, and each one picks up where the last left off:

```
data ─► 00 audit ─┬─► 01 sync ────┐
                  └─► 02 impact ──┴─► 03 fusion ─► final results
```

## How the notebooks are organized

Every notebook follows the same eight sections, so it's easy to follow one step
across all of our experiments:

**0 Setup · 1 Question · 2 Data view · 3 Methods · 4 Fit/train · 5 Evaluation · 6 Uncertainty · 7 Handoff**

Results are saved to `results/<notebook>/` as figures, tables, and handoff files
that the next notebook reads.

## Getting started

1. Create the environment: `conda env create -f environment.yml`
2. Point `DATA_ROOT` in `giw_prep.py` to the Gaze-in-Wild data folder (the data is not stored in this repo).
3. Run the notebooks in order, starting with `00_data_audit_stats.ipynb`.

## Our ground rules

- Known offsets are created in exactly one place (`giw_prep.inject_offset`), and only the head stream is shifted.
- We hold out one participant at a time, using the same participants as the original Gaze-in-Wild study (1, 2, 3, 6, 8, 9, 12, 16, 17, 22).
- When several people labelled the same recording, each label counts as 1/N, following the original study.

## Open questions we're working through

These are marked `CONCERN Cn` in the code so we can find them later.

- **C1:** Shift the full recording first, then cut it into windows.
- **C2:** Train the classifiers on aligned data and test them across offsets, so later experiments can reuse them fairly.
- **C3:** Pick the samples used for sync estimation without using hand labels.
- **C4:** Make sure every offset estimate comes from a model that never saw that participant.
- **C5:** Use all recordings for sync estimation, including the ones without labels.
- **C6:** Choose the offset ranges after the data audit.

## Reference

R. Kothari, Z. Yang, C. Kanan, R. Bailey, J. B. Pelz, G. J. Diaz.
"Gaze-in-wild: A dataset for studying eye and head coordination in everyday activities."
*Scientific Reports* 10, 2539 (2020). doi:10.1038/s41598-020-59251-5
