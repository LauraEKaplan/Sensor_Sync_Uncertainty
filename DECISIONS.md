# Decisions

Every choice we made, why, and whether it is settled. **Provisional** means we expect to revisit it.
The settings live in `data_prep.py`, section 1.

## What the experiment tests

| Decision | Status | Why |
|---|---|---|
| Gaze-in-Wild is a testbed, not the subject | Settled | We construct the timing errors, so they can represent sensor synchronization problems in general. The eye-head reflex supplies a physical link between the two streams. |
| Three techniques: reflex equation (01, process-based), CNN (02, data-driven), Fourier neural operator (03, hybrid) | Settled | The three modelling routes in our course notes. Caveats for the report: 02 and 03 differ both in what is learned and in how the delay is read out (predicted vs searched), and each technique uses a different kind of error bar. |
| Two conditions: A, the calibration exercise; B, ordinary activity | Settled | A is the control: the exercise is designed so the reflex equation applies, and learners can at best perform as well as it. B is the main test: the reflex equation is incomplete there (it shows an apparent 15 ms lag there, `investigations/lag_15ms`). |
| In condition B the learned techniques use every confident moment; the equation keeps its own moments | Settled | Choosing which moments to trust is part of what a learner could add. An earlier design restricted learners to the equation's moments, which only let them match it. |
| Three kinds of timing error: offset, skew, jitter | Settled | The main categories of clock error between sensors (README [2]-[4]). Jumps are a planned extension: they need scoring for segments that contain the jump. |
| The head stream is always the late one | Settled | Keeps the problem one-directional, as in this dataset. |
| Random test delays between 0 and 1 s; learned techniques train on 0 to 0.2 s | Provisional | Random values do not line up with any technique's search steps, and the wide range includes large delays that really occur (the authors' own offsets reached 1.1 s). Training on the smaller range makes large delays an extrapolation test. |
| Skew and jitter move the delay within each segment: skew drifts up to 0.3 s per minute (up to 50 ms in 10 s); jitter is a random walk of about 30 ms over 10 s. The movement starts fresh in each segment and averages to zero there, so each segment's true delay is the drawn delay. | Provisional | Our first version used realistic values (20 ms per minute; independent 5 ms per sample). Within a 10 s segment those barely move the delay, so skew and jitter behaved like offset (audit, 8 Dec). That is itself a finding: realistic skew and jitter do not matter for estimates over short windows. The new values are stress tests of each technique's constant-delay assumption. Starting fresh per segment keeps every delay inside the search range and the head always late. Offset cases are unchanged (checked sample by sample). Estimating the drift itself (delay at the start and end of a segment) is the next step, and likely needed for mitigation. |
| 10 test timing errors per recording, drawn the same way for every technique | Settled | Every technique gets exactly the same test cases. |
| Each segment's true delay is the average lateness inside it | Settled | Gives one correct answer per segment for offset, skew and jitter alike. |

## Data

| Decision | Status | Why |
|---|---|---|
| Use the authors' processed recordings (`ProcessData`), switchable with `DATA_VERSION` | Provisional | Already aligned by the authors. `ProcessData_cleaned` gave the same delays in every test. |
| Treat the authors' alignment as zero delay | Settled | Inside the calibration exercise our equation agrees with their alignment to within about 1 ms. |
| Use all 68 recordings | Settled | Estimating a delay needs no labels. |
| Drop samples with eye-tracker confidence below 0.3 or above 1 | Settled | The authors' threshold; values above 1 are invalid (our partner's statistics). |
| Moments the equation uses: head speed above 10 deg/s, eye speed below 120 deg/s, chosen from the signals, never the labels | Provisional | The reflex only cancels while the head moves and the eyes are not jumping; most recordings have no labels. |
| One estimate per 10-second segment; skip segments with under 2 s of the equation's moments | Provisional | Fits inside the short calibration exercise (median 13 s) and gives many repeated checks of coverage. Every technique is tested on the same segments. |
| Each segment carries 1 s of extra head signal beyond the largest searched delay | Settled | Lets every candidate delay be tried without losing the segment's edges. |
| Search delays from -0.1 to 1.2 s, one sample (3.3 ms) apart | Settled | Covers every test delay with room on both sides. |
| Save results in a separate folder per condition, timing error and data version | Settled | Reruns never overwrite other settings. Earlier fixed-delay results are in `results/archive/fixed_delays/`. |

## Technique 01: reflex equation

| Decision | Status | Why |
|---|---|---|
| Open with the authors' cross-correlation, on the same moments | Settled | Technique 01 is the authors' approach plus error bars; the check that it finds no delay on aligned data is a verification. |
| Gain by least squares, one per direction, never below 0 | Settled | Like fitting a spring's compliance in our notes; a negative gain is not the reflex. |
| Error bars from Bayes' theorem with a flat prior over candidate delays | Settled | The course's Bayesian calibration. |
| Correct for correlated samples with an effective number of values, n(1 - ρ)/(1 + ρ) | Provisional | Neighbouring samples are not independent. Coverage still falls short of 95% (open question 2). |

## Techniques 02 and 03: learned

| Decision | Status | Why |
|---|---|---|
| Hold out one participant at a time (1, 2, 3, 6, 8, 9, 12, 16, 17, 22), with one more set aside for validation | Settled | Same held-out participants as the Gaze-in-Wild authors. |
| Two error-bar versions each: 02 spread only / spread + ensemble disagreement; 03 ensemble disagreement only / ensemble + fit sharpness | Settled | Separates noise in the data (aleatoric) from what the models do not know (epistemic). |
| CNN: 8 convolution layers reaching about 1.7 s, batch normalisation, average over usable moments; Gaussian maximum likelihood with Adam; 20 epochs; 50 training timing errors per recording in A, 10 in B | Provisional | Reaches every test delay; any segment length. A single-fold test showed validation improving until about epoch 15-20 (`investigations/cnn_single_fold_full_data`). B has many more segments per recording, hence fewer timing errors. |
| Operator: Fourier neural operator, 4 layers, 64 waves, 1 s of context on each side; trained on recordings with no added delay; 35 epochs | Provisional | Can represent the reflex equation and its smoothed form plus nonlinear effects. Earlier runs stopped improving at a median of epoch 19. |
| Choose the learners' main settings by a small search before the full runs: CNN width (16, 32, 64) × learning rate (0.0003, 0.001, 0.003); operator width (16, 24, 48) × waves kept (32, 64, 128) | Settled | A fair comparison needs tuned learners, and our course notes choose models by validation error. Tuning uses only the 10 participants never held out for testing (7 train, 3 validate), on condition B with offset, and the best settings are used for every run: CNN width 64, learning rate 0.003; operator width 16, 64 waves (tied with width 24, so we take the smaller). Epochs are still chosen by validation loss. 01 has nothing learned to tune. |
| Ensemble of 3 per fold | Provisional | Ensemble disagreement alone was far too narrow in earlier runs; we keep it as the proposal's version. |

## Comparing the techniques (04)

| Decision | Status | Why |
|---|---|---|
| Compare only test cases every technique estimated, within each condition and timing error | Settled | Learned techniques only estimate the 10 held-out participants. |
| Main error-bar versions: 01 corrected, 02 spread + disagreement, 03 ensemble + fit sharpness | Provisional | The most complete version of each technique's uncertainty; 04 also shows every version. |
| One number per participant and a paired Wilcoxon signed-rank test (at least 6 participants) | Settled | Segments from one participant are not independent (our partner's limitations note, item 13). |
| Report typical delays (within training) and large delays (beyond training) separately | Settled | That split is where the hypothesis makes its predictions. |

## Impact and mitigation (05, 06) and the response-model ladder (03b)

| Decision | Status | Why |
|---|---|---|
| Gaze-event classes: fixation (codes 1 and 5), pursuit (2), saccade (3); unlabelled (0) and blinks (4) not scored; sample-level Cohen's kappa with each labeller of a recording weighted equally | Settled | The authors' own classes and metric (Kothari et al. 2020, Table 5; their labeller code maps the numbers). |
| One small dilated CNN for gaze events, identical for eye only and eye + head; class weights by rarity; best epoch by validation loss | Settled | Any difference between the two models comes from the head signal. Aligned kappa 0.51-0.74 per participant, in line with the authors' 0.54-0.63. |
| Folds: each of the 10 held-out participants tested in turn; validation participant taken in turn from the 6 labelled participants never tested | Settled | Same test participants as notebooks 02-03, so 06 can use their delay estimates. All 10 held-out participants have labels. |
| 05 main question (chosen before running): the delay at which eye + head falls to eye only, with an offset | Settled | One number tells us how accurate the delay estimates need to be. Result: median 312 ms (231-390 ms from resampling participants); 2 of 10 participants gain nothing from the head even aligned. |
| 06 test cases: the delay estimators' own test segments in condition B (delays 0-1 s) | Settled | The estimates and error bars already exist for exactly these segments. |
| 06 main question (chosen before running): learned weighting vs correcting with the CNN's estimate, condition B, offset, Wilcoxon over 10 participants | Settled | Result: 4 of 10, median -0.012 kappa, p = 0.23. A control trained the same way without the error-bar input scored about the same (-0.009), so the error bar adds nothing for this classifier. |
| 03b ladder: each step changes only the response model inside notebook 01's search and error bars | Settled | Shows what each added piece of complexity buys. Run with the equation's moments and with every confident moment (the operator's moments in condition B). |

## Running on the Tufts cluster

| Decision | Status | Why |
|---|---|---|
| Code, data and environment under `/cluster/tufts/panettalab/lkapla09/` (`Sensor_Sync_Uncertainty/`, `data/Gaze-in-Wild/`, `conda_envs/sensorsync`) | Settled | Follows the existing project layout there. Only `ProcessData` and `LabelData` were copied. |
| `sensorsync` environment mirrors `sp2026` (Python 3.11, PyTorch 2.11 for CUDA 12.9) plus pandas and pyarrow | Settled | Runs on every GPU on the cluster; built by `slurm/build_environment.sbatch`. |
| 01, 00 and 04 run on the CPU partition; 02 and 03 take any free GPU | Settled | 01 needs no GPU, and accepting any GPU shortens queue waits. |
| Each run saves a filled-in copy of its notebook, figures inside, as `results/<notebook>/<settings>/<notebook>_executed.ipynb` | Settled | Results can be read in Jupyter on the cluster or after copying them back; the notebooks at the top stay clean templates. |
| Order: `submit_check.sh`, then `submit_tuning.sh`, then `submit_all.sh` | Settled | The check confirms everything works and builds the fast copies once; tuning fixes the learners' settings before the full runs. |

## Our partner's statistical analysis (`SciML_Gaze/`)

Her scripts stand on their own; the notebooks use their findings. Her archive `11673645` is our `ProcessData` and
`11673717` our `ProcessData_cleaned`. Her lag sign is the opposite of ours (positive = eye lags head).

| Her finding | How we use it |
|---|---|
| A few confidence values lie outside 0 to 1 | We drop confidence above 1 |
| The cleaned version changes only the head signals meaningfully | The two versions are nearly interchangeable |
| Whole-recording lag depends strongly on which samples are included | Supports our condition A/B split (`investigations/lag_15ms`) |
| Synthetic recovery needed each recording's own starting lag ("oracle-assisted") | Condition A recovers added delays without it |
| Peak width is not calibrated uncertainty; held-out evaluation was outstanding | Our error bars, coverage checks and held-out folds address both |
| Built-in and hand labels do not line up; labeller agreement κ ≈ 0.74 | Matters only for the downstream-impact extension |
| 20 participants in the data versus 19 in the paper; 13 recordings lack head-drift data | Noted for the report |

## Open questions

1. **Large misses in ordinary activity.** About 1 in 5 earlier equation estimates there missed by more than 50 ms. Start with the recordings where our partner's synthetic tests failed (P2-T2, P8-T2, P11-T2, P22-T3).
2. **Coverage gap.** The equation's and operator's corrected 95% error bars reached 81-86% coverage. Try a correction that accounts for resemblance between leftovers beyond the next sample.
3. **Data version.** `ProcessData` or `ProcessData_cleaned`; no difference so far.
