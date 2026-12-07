# Decisions

Every choice we made, why we made it, and whether it is settled.
**Provisional** means we chose it to get started and expect to revisit it.
The settings themselves live in `data_prep.py`, section 1.

## Data

| Decision | Status | Why |
|---|---|---|
| Use the authors' processed recordings (`ProcessData`), switchable with `DATA_VERSION` | Provisional | They are already aligned by the authors, so we can treat them as zero delay. `ProcessData_cleaned` changes only the head signal and gave the same delays in every test (`investigations/lag_15ms`); our partner is checking what it fixes. |
| Treat the authors' alignment as zero delay | Settled | The authors aligned each recording on its calibration routine, and there our reflex model agrees with them to within about 1 ms (`investigations/lag_15ms`). |
| Use all 68 recordings for estimating delays | Settled | Estimating a delay needs no labels, so unlabelled recordings are usable too. |
| Drop samples with eye-tracker confidence below 0.3 | Settled | Same threshold as the Gaze-in-Wild authors. |

## Choosing moments

| Decision | Status | Why |
|---|---|---|
| Keep moments with head speed above 10 deg/s | Provisional | The cancellation is only possible while the head is moving. |
| Keep moments with eye speed below 120 deg/s | Provisional | Leaves out saccades, where the eye jumps faster than the head can explain. |
| Choose moments from the signals only, never the hand labels | Settled | Most recordings have no labels, and the rule must work the same everywhere. |
| Train and test on the calibration routine only (`MOMENTS_FOR_TRAINING` and `MOMENTS_FOR_TESTING = "calibration_routine"`) | **Temporary** (preliminary report) | Clean, consistent data where the reflex model applies, and quick to run: about 12 minutes of usable moments instead of about 150. In everyday activity the simple reflex model shows an apparent 15 ms lag. For the final report we plan to switch back to `"everyday"`, which gives more data and a stronger test of extrapolation. Our hypotheses are unchanged. |
| Separate settings for training moments and testing moments | Settled | Lets us train the learned techniques on everyday activity but still test every technique on the same data, if they overfit the small routine data. |

## Delays and segments

| Decision | Status | Why |
|---|---|---|
| Positive delay = head signal arrives late | Settled | One convention everywhere: delayed head(t) = head(t - delay). This matches the Gaze-in-Wild authors' code, where a positive `ETG_toff` moves the eye timestamps later to line them up with the head (inferred from their code). Our partner's statistics scripts use the opposite sign (positive = eye lags head); her lag numbers are flipped when we quote them. |
| Add the delay to the whole recording, then cut segments | Settled | No segment loses data at its edges. |
| Estimate one delay per 10-second segment | **Temporary** (preliminary report) | A recording has one true delay, but segments give many repeated, independent checks of coverage. The calibration routine is short (median 13 s), so we use 10 s; with everyday activity we used 30 s. Section 11 of notebook 01 compares 5, 10 and 20 s. |
| Learned techniques must accept any segment length | Settled | Changing the segment length or the data settings then never forces a redesign. |
| Save results in a separate folder for each combination of data settings | Settled | A rerun with other settings never overwrites earlier results, and notebook 04 only compares like with like. |
| Skip segments with less than 2 s of usable moments | Provisional | Too little data for a meaningful estimate. |
| Search delays from -400 to +400 ms, one sample (3.3 ms) apart | Provisional | Covers every added delay with room to spare. |
| Training range -100 to +100 ms; extrapolation tests out to +/-300 ms | Provisional | Half of the authors' own delays were between 96 and 138 ms (median 105 ms, notebook 00); a few were much larger (up to 1.1 s). |

## Technique 1: reflex model

| Decision | Status | Why |
|---|---|---|
| Open with the authors' cross-correlation | Settled | Technique 1 is the authors' approach plus error bars, so we start from their method and check it finds zero delay on their aligned data (verification). |
| Run cross-correlation on the same chosen moments as the reflex model | Settled | The two methods then differ only in how they score a delay. Using every moment gave much worse estimates. |
| Fit the gain by least squares, one gain per direction, not allowed below 0 | Settled | Same as fitting a spring's compliance in our notes; a negative gain is not the reflex. |
| Error bars from Bayes' theorem with a flat prior over candidate delays | Settled | Matches the course's Bayesian calibration; turns "how sharply the fit gets worse" into probabilities. |
| Correct for correlated samples with an effective number of values, n(1 - ρ)/(1 + ρ) | Provisional | Neighbouring samples are not independent; this is the simplest common correction. |
| Physics-based classical fit, not a physics-informed neural network | Settled | Our course notes describe exactly this kind of parameter identification for a physics-based model. |

## Techniques 2 and 3 (learned)

| Decision | Status | Why |
|---|---|---|
| Hold out one participant at a time (1, 2, 3, 6, 8, 9, 12, 16, 17, 22) | Settled | Same participants as the Gaze-in-Wild authors, for comparability. |
| Frame the techniques as process-based (01), purely data-driven (02) and hybrid (03) | Settled | The three modelling routes in our course notes. Two caveats for the report: 02 and 03 differ both in what is learned and in how the delay is read out (predicted directly vs found by search), and each technique uses a different kind of error bar. |
| Report both kinds of uncertainty for the CNN (02): its predicted spread alone, and that spread plus the disagreement across an ensemble of 3 networks | Provisional | The predicted spread captures noise in the data (aleatoric); the ensemble disagreement adds what the models do not know (epistemic). Keeping both shows what the disagreement adds, like the naive and corrected error bars in 01. |
| CNN input: the same segments and kept moments as 01, as 5 rows (4 velocities + kept-moments row); unkept moments set to 0 | Provisional | The CNN then sees exactly the moments the reflex model uses, so differences come from the technique, not the data. |
| CNN design: 6 convolution layers with neighbours 1 to 32 samples apart, then an average over kept moments; outputs a delay and the log of its variance | Provisional | Reaches about 400 ms in each direction, covering every delay we test; the average lets it accept any segment length. |
| CNN training: Gaussian negative log-likelihood with Adam; 50 random training-range delays per recording; batch normalisation after each convolution; 20 epochs; keep the epoch with the lowest loss on one set-aside training participant | Provisional | Maximum likelihood ties the spread to how often the network misses; the set-aside participant checks generalisation without touching the test participant. The first quick run (20 delays per recording, no batch normalisation, 30 epochs) only learned to predict the average delay, so we added examples and stabilised training. A single-fold test with all participants (`investigations/cnn_single_fold_full_data`) showed validation loss improving until about epoch 15-20, so we use 20 epochs and 50 delays per recording for the full run. |

## Comparing the techniques (04)

| Decision | Status | Why |
|---|---|---|
| Compare only the test cases (segment and added delay) every technique estimated | Settled | Quick and full runs cover different participants; this keeps every comparison like with like. |
| Main error-bar version per technique: 01 corrected, 02 spread + ensemble disagreement, 03 ensemble + fit sharpness | Provisional | Each is the more complete version of that technique's uncertainty; section 5 of 04 still shows every version. Revisit 03 once its error bars are tuned. |
| Compare techniques across participants with one number per participant and a paired Wilcoxon signed-rank test (at least 6 participants) | Settled | Segments from one participant are not independent (our partner's limitations note, item 13). |

## Our partner's statistical analysis (`SciML_Gaze/`)

The scripts and results in `SciML_Gaze/` are our descriptive statistics of the dataset. They stand on their own:
the experiment notebooks use their findings but do not rerun them. Her scripts name the two data folders by
their download archive numbers:

| Her name | Our name |
|---|---|
| archive `11673645` | `ProcessData` |
| archive `11673717` | `ProcessData_cleaned` |

We keep our own data location (`data_prep.DATA_FOLDER`) and folder names.

| Her finding | How we use it | Where |
|---|---|---|
| A few confidence values lie outside 0 to 1 | We now also drop samples with confidence above 1 | `data_prep.usable_sample_mask` |
| The cleaned version changes the head signals (mean change about 1.6 deg/s horizontally) and what is computed from them; eye-signal differences are rounding noise (about 10⁻¹⁴) | Supports treating the two versions as nearly interchangeable for delay estimation | Data, row 1 |
| Over whole recordings, the eye lags the head by a median 85 ms horizontally and 13 ms vertically at confidence 0.3, falling to 17 ms and 3 ms at confidence 0.9 | Independent support for our finding that the apparent lag depends on which moments are included, and is larger horizontally; our calibration-routine setting removes it | `investigations/lag_15ms` |
| Synthetic delays are recovered within 10 ms in about 99% of cases only after subtracting each recording's own starting lag, which needs the unshifted recording ("oracle-assisted") | Our calibration-routine setting recovers added delays without that subtraction (mean error +0.4 ms) | Notebook 01 |
| Correlation peak width measures ambiguity, not statistically meaningful uncertainty; held-out evaluation and uncertainty checks were outstanding | These are exactly what our Bayesian error bars, coverage checks and leave-one-participant-out folds provide | Notebooks 01-04 |
| Her worst synthetic failures are vertical, in recordings P2-T2, P8-T2, P11-T2 and P22-T3 | Recordings to check first for our large everyday-activity misses | Open question 2 |
| The labels built into the recordings ({0, 1, 4}) and the hand labels ({0-5}) do not line up; labeller agreement κ ≈ 0.74 | Not used by the three techniques; matters for the parked classification extensions | Set aside for later |
| 20 participants in the data versus 19 in the paper; 13 recordings lack head-drift data | Noted for the report; we do not use the head-drift fields | Report |

## Set aside for later

| Decision | Status | Why |
|---|---|---|
| Misalignment impact on classification, and uncertainty-aware fusion | Parked | Our focus is the three techniques. These may return as a follow-up section in each technique notebook. The original outlines are in `backup_files/` (local only). |

## Open questions

1. **The 15 ms in everyday activity.** It comes from everyday moments the simple reflex model does not describe, not from the data or our code (`investigations/lag_15ms`). For now we use the calibration routine; decide how to treat the shift when we switch back to everyday activity for the final report.
2. **Large misses.** About 1 in 5 reflex-model estimates from everyday activity misses by more than 50 ms. Check which segments these are, starting with the recordings where our partner's synthetic tests failed (P2-T2, P8-T2, P11-T2, P22-T3).
3. **Data version.** `ProcessData` or `ProcessData_cleaned`. No difference so far.
4. **Coverage gap.** On the calibration routine our corrected 95% error bars reach 84% coverage, slipping as segments get longer. Try a correction that accounts for resemblance between leftovers beyond the next sample.
