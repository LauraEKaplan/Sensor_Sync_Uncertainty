# Investigation: the 15 ms shift

**Question.** On the authors' aligned recordings, notebook 01 found that the eye best matches the head
signal from about 15 ms earlier, so every estimate came out about 15 ms below the delay we added.
Where does that come from?

**How we checked.** `run_lag_tests.py` (its own loader, independent of `data_prep.py`) measures the
leftover lag on all 68 recordings, in both data versions. Negative = the eye lags the head.
We also read the authors' processing code (github.com/RSKothari/Gaze-in-Wild) to see how the
velocities and their alignment were made.

## Results (median over 68 recordings, `ProcessData`)

| Test | Leftover lag | What it tells us |
|---|---|---|
| Our reflex fit, whole recording | -13.6 ms | the shift we saw in notebook 01 |
| 1. Per participant | -58 to +4 ms | not one fixed processing delay; it varies by person |
| 2. Eye velocity rebuilt from the unfiltered eye direction | -13.7 ms | the authors' filtering is not the cause (their filters are zero-phase anyway) |
| 3. Horizontal only / vertical only | -28.8 / -5.3 ms | mostly a horizontal effect |
| 4. Change during a recording | about -2 ms per minute, spread on both sides of 0 | no clear drift |
| 5. The authors' method (eye vs head speed, calibration routine) | -0.6 ms | their alignment is accurate where they measured it |
| 6. Our reflex fit inside / outside the calibration routine | -0.5 / -16.8 ms | **the shift only appears in everyday activity** |
| 7. `ProcessData_cleaned` instead | -13.5 ms | the data version is not the cause |

## What we conclude

The authors aligned each recording on its calibration routine, where the participant keeps their eyes
on a target and deliberately moves their head: pure reflex cancellation. There, our reflex model agrees
with their alignment to within about 1 ms. In everyday activity our moment-picking rule (head moving,
eye not jumping) also lets in eye-head movements that are not pure reflex cancellation, especially
horizontal ones, so the simple reflex model is outside its domain of validity and reports an apparent lag.

We are not using the wrong data. The difference is which moments we take from it.

## What we changed

`data_prep.MOMENTS_FOR_TRAINING` and `data_prep.MOMENTS_FOR_TESTING` now switch between `"everyday"`
(the whole recording) and `"calibration_routine"`; the preliminary report uses the calibration routine for both. `data_prep.DATA_VERSION` switches between the two data folders.
Notebook 01 with each setting (quick run, 4 participants):

| Setting | Mean error | Typical miss | Coverage of corrected 95% error bars | Median 95% width | Segments |
|---|---|---|---|---|---|
| everyday, ProcessData | -39.1 ms | 16.7 ms | 76% | 82 ms | 1034 |
| calibration routine, ProcessData | +0.4 ms | 1.8 ms | 89% | 10 ms | 132 |
| everyday, ProcessData_cleaned | -39.3 ms | 16.4 ms | 76% | 81 ms | 1034 |

Detailed outputs are in `results/`. Rerun with:
`python investigations/lag_15ms/run_lag_tests.py` (about 2 minutes).
