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
| Positive delay = head signal arrives late | Settled | One convention everywhere: delayed head(t) = head(t - delay). |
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
| Which uncertainty each technique reports | Open | A predicted spread captures noise in the data (aleatoric); an ensemble captures what the model does not know (epistemic). |

## Set aside for later

| Decision | Status | Why |
|---|---|---|
| Misalignment impact on classification, and uncertainty-aware fusion | Parked | Our focus is the three techniques. These may return as a follow-up section in each technique notebook. The original outlines are in `backup_files/` (local only). |

## Open questions

1. **The 15 ms in everyday activity.** It comes from everyday moments the simple reflex model does not describe, not from the data or our code (`investigations/lag_15ms`). For now we use the calibration routine; decide how to treat the shift when we switch back to everyday activity for the final report.
2. **Large misses.** About 1 in 5 reflex-model estimates from everyday activity misses by more than 50 ms. Check which segments these are.
3. **Data version.** `ProcessData` or `ProcessData_cleaned`. No difference so far.
4. **Coverage gap.** On the calibration routine our corrected 95% error bars reach 84% coverage, slipping as segments get longer. Try a correction that accounts for resemblance between leftovers beyond the next sample.
