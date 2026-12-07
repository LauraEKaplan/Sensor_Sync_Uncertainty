# Sensor_Sync_Uncertainty

**Laura Kaplan · Samhita Mallavarapu**
CS 152 Scientific ML · Final Project · Professor Abani K. Patra

## Measuring and Mitigating Multimodal Sensor Synchronization Uncertainty

Wearable sensors rarely tick in perfect synchronization. When eye-tracking and head-motion
streams drift apart by even a fraction of a second, models that combine them can
quietly get worse.

We study this using the [Gaze-in-Wild](https://doi.org/10.1038/s41598-020-59251-5)
dataset. During a steady fixation, the eyes counter-rotate against the head
(the vestibulo-ocular reflex), so eye and head velocities cancel only when the two
streams are aligned. That gives us a physical reference for timing.

Our main question: **can we estimate the delay between the two streams, with error bars we can trust?**
We add delays we know to the head signal and compare three techniques for recovering them:

1. **A physics-based reflex model** (one gain and one delay), starting from the authors' cross-correlation
2. **A learned network** (CNN) that reads the delay from the signals
3. **A neural operator** that learns how eye motion cancels head motion

These follow the three modelling routes in our course notes: process-based (1), purely data-driven (2) and hybrid (3).

Two follow-up questions are set aside for later: how much misalignment hurts gaze-event
classification, and whether a classifier that knows the sync uncertainty can recover the loss.

> Work in progress: all notebooks run end to end. 01 has a full run; 02 and 03 have quick runs and are being tuned.

> **Temporary restriction for the preliminary report.** Our current runs train and test only on the
> eye tracker's calibration routine (about 12 minutes of usable data instead of about 150), with
> 10-second segments, so everything runs quickly. Our hypotheses are unchanged. For the final report
> we plan to switch back to everyday activity, which gives far more data and a stronger test of
> extrapolation. The switch is a setting in each notebook's setup cell (see "Data settings" below).

## Contents

| File | What it does |
|---|---|
| `data_prep.py` | Shared data steps: loading, choosing moments, adding known delays, segments, participant folds |
| `shared_scoring.py` | Shared scoring and the four standard figures every technique gets |
| `00_data_audit.ipynb` | A first look at the data: what we can use, and the authors' own delays |
| `01_physics_vor_fit.ipynb` | Technique 1: the authors' cross-correlation, then the reflex model with error bars |
| `02_cnn_offset.ipynb` | Technique 2: a learned network (CNN) with an ensemble for error bars |
| `03_neural_operator.ipynb` | Technique 3: a Fourier neural operator with an ensemble for error bars |
| `04_compare_methods.ipynb` | All three side by side, and whether the evidence supports our hypothesis |
| `DECISIONS.md` | Every choice we made, why, and whether it is final |
| `SciML_Gaze/` | Our descriptive statistics of the dataset (scripts and results); findings we use are listed in `DECISIONS.md` |
| `investigations/` | Side checks, kept apart from the main code (for example, where the apparent 15 ms lag comes from) |

The notebooks run in order. Each technique saves its estimates in the same format, and 04 compares them:

```
data ─► 00 audit ─► 01 reflex model ──┐
                    02 network ───────┼─► 04 compare
                    03 operator ──────┘
```

## Organization logic

The three technique notebooks share the same sections, so we can follow one step across
all of them and see exactly where each technique differs:

1. What we are trying to do
2. Loading one recording
3. Picking the moments where eye and head should cancel
4. Adding a delay we know, so we can check our answers
5. – 7. **The technique itself** (the only sections that differ)
8. Running every segment at every added delay
9. How close are our estimates to the delay we added?
10. Are our error bars honest?
11. A closer look (one extra question per technique)
12. What we learned

Results are saved to `results/<notebook>/<data settings>/` as figures, tables, and files that later notebooks read.

## Data settings

Set in each notebook's setup cell (defaults in `data_prep.py`, section 1):

| Setting | Options | Current |
|---|---|---|
| `DATA_VERSION` | `"ProcessData"`, `"ProcessData_cleaned"` | `"ProcessData"` |
| `MOMENTS_FOR_TRAINING` (learned techniques) | `"everyday"`, `"calibration_routine"` | `"calibration_routine"` (temporary) |
| `MOMENTS_FOR_TESTING` (every technique) | `"everyday"`, `"calibration_routine"` | `"calibration_routine"` (temporary) |
| `SEGMENT_LENGTH_SECONDS` | any length | `10` |

Each combination saves to its own results folder, for example
`results/01_physics_vor_fit/ProcessData__train-calibration_routine__test-calibration_routine__10s/`,
so switching never overwrites earlier results, and `04_compare_methods` only compares techniques run with the same settings.
Every estimate also records the settings that produced it.

## Words we use carefully

- **Calibration** means estimating a model's parameters from data, as in our course notes.
  Fitting the reflex model's gain and delay is calibration.
- **Coverage** is how often an error bar contains the true value. An honest 95% error bar has 95% coverage.
  (Our proposal called this "well-calibrated"; we use "coverage" to keep the two ideas apart.)
- **Interpolation / extrapolation**: testing on delays inside / outside the range a learned technique trained on.

## Getting started

1. Create the environment: `conda env create -f environment.yml`
2. Point `DATA_FOLDER` in `data_prep.py` to the Gaze-in-Wild data folder (the data is not stored in this repo).
3. Run `00_data_audit.ipynb`, then the technique notebooks, then `04_compare_methods.ipynb`.

## Established rules

- Known delays are created in exactly one place (`data_prep.add_known_delay`), and only the head signal is shifted.
- Delays are added to the whole recording before it is cut into segments.
- Moments are chosen from the signals alone, never from the hand labels.
- Learned techniques are tested on participants they never trained on, one held-out participant at a time,
  using the same participants as the original Gaze-in-Wild study (1, 2, 3, 6, 8, 9, 12, 16, 17, 22).

## Open questions

See `DECISIONS.md` for the full list. The main ones right now:

- Everyday activity shows an apparent 15 ms lag that the calibration routine does not (see `investigations/lag_15ms`).
  How do we treat it when we switch back to everyday activity for the final report?
- About 1 in 5 everyday-activity estimates misses by more than 50 ms. Which segments are these?
- Our corrected error bars reach 84% coverage instead of 95%. Can a better correction for correlated samples close the gap?
- Which data version is our main one: `ProcessData` or `ProcessData_cleaned`? No difference so far.
- Which kind of error bar the learned techniques should give (noise in the data, or what the model does not know).

## Reference

R. Kothari, Z. Yang, C. Kanan, R. Bailey, J. B. Pelz, G. J. Diaz.
"Gaze-in-wild: A dataset for studying eye and head coordination in everyday activities."
*Scientific Reports* 10, 2539 (2020). doi:10.1038/s41598-020-59251-5
