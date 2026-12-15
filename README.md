# Sensor_Sync_Uncertainty

**Laura Kaplan · Samhita Mallavarapu**
CS 152 Scientific ML · Final Project · Professor Abani K. Patra

## Measuring and Mitigating Multimodal Sensor Synchronization Uncertainty

When two wearable sensors record the same person, their timestamps rarely line up perfectly. Models that combine
them can quietly get worse when one stream runs late.

**Our question:** can a method recover how late one sensor stream is, and say honestly how sure it is, even when
the physical link between the two streams is only partly understood?

The usual approach needs a controlled exercise where that link is clean, and gives one number with no error bar.
A method that works on ordinary recordings, with honest error bars, could sync or check any recording.

**Testbed.** We use the [Gaze-in-Wild](https://doi.org/10.1038/s41598-020-59251-5) eye-tracking and head-motion
data [1]. When we look at a target and turn our head, a reflex turns the eyes the opposite way, so the two streams
should mirror each other; that is the physical link. The authors already aligned the streams, so we add timing
errors we know and check how well each technique recovers them.

> Work in progress: every notebook runs end to end; full runs of the current design are next.

## What we test

**Three techniques**, following the three modelling routes in our course notes:

| | Technique | Route | How it finds the delay |
|---|---|---|---|
| 01 | Reflex equation (eye = -gain × head) | process-based | searches for the delay where the equation fits best |
| 02 | Convolutional neural network (CNN) | data-driven | predicts the delay directly |
| 03 | Fourier neural operator | hybrid | learns how eyes respond to the head, then searches like 01 |

**Two conditions**, for how clean the link between the streams is:

| | Condition A | Condition B |
|---|---|---|
| Data | The calibration exercise (eyes on a target, head moving) | Whole recordings of ordinary activity |
| Link | The reflex equation applies by design | The reflex equation is incomplete |
| Moments each technique uses | Only those the equation can use | Equation: its moments only. Learned techniques: every confident moment |
| Role | Control: can learners perform as well as the reflex equation? | Main test: can learners outperform the reflex equation? |

**Three kinds of timing error**, the main categories of clock error between sensors [2]-[4]. The head stream is
always the late one.

| Kind | What happens |
|---|---|
| Offset | The streams started at different times: a constant delay [2], [3] |
| Skew | One clock runs at a different rate, so the delay drifts [2], [3] |
| Jitter | Random timing errors [4]; ours wander slowly, so the delay moves |

Every technique gives one delay per 10 s segment and assumes it is constant there. Skew and jitter make it move
within the segment (up to about 50 ms): a stress test, since real clocks drift far less.

Each test segment's true delay is random between 0 and 1 s. The learned techniques train only on delays up to 0.2 s,
so larger delays test whether they extrapolate.

**Hypothesis** (from our proposal): the equation keeps honest error bars for delays beyond the training range; the
learned techniques are sharper within it but overconfident beyond it.

**Next:** sudden jumps in the timing error (dropped data, restarts), and the impact of each kind of timing error on
downstream models and how our estimates could mitigate it.

## Words we use carefully

- **Calibration:** estimating a model's parameters from data, as in our course notes (fitting the gain and delay).
- **Coverage:** how often an error bar contains the true delay. An honest 95% error bar has 95% coverage.

## Contents

| File | What it does |
|---|---|
| `data_prep.py` | Shared data steps: loading, choosing moments, timing errors, segments, participant folds |
| `shared_scoring.py` | Shared scoring and the four standard figures |
| `00_data_audit.ipynb` | A first look at the data |
| `01_physics_vor_fit.ipynb` | Technique 01: the authors' cross-correlation, then the reflex equation with error bars |
| `02_cnn_offset.ipynb` | Technique 02: a CNN with an ensemble for error bars |
| `03_neural_operator.ipynb` | Technique 03: a Fourier neural operator with an ensemble for error bars |
| `04_compare_methods.ipynb` | All techniques, conditions and timing errors side by side |
| `DECISIONS.md` | Every choice we made and why |
| `WRITEUP_NOTES.md` | Points to demonstrate in the write-up |
| `SciML_Gaze/` | Our descriptive statistics of the dataset |
| `investigations/` | Side checks kept apart from the main code |

The technique notebooks share the same sections; only sections 5-7 (the technique itself) differ:
1 What we are trying to do · 2 Loading one recording · 3 Picking moments · 4 Adding a timing error ·
5-7 The technique · 8 Running every test case · 9 Accuracy · 10 Honest error bars · 11 A closer look · 12 What we learned

## Running

1. `conda env create -f environment.yml`
2. Point `DATA_FOLDER` in `data_prep.py` (or the `GIW_DATA_FOLDER` environment variable) to the Gaze-in-Wild data.
3. In each technique notebook's setup cell, choose `CONDITION` (`"A"` or `"B"`), `DESYNC_TYPE`
   (`"offset"`, `"skew"` or `"jitter"`) and `QUICK_RUN` (`True` for four participants, `False` for everyone).
4. Run 00, then 01-03 for each combination, then 04. Results are saved in
   `results/<notebook>/<condition>__<timing error>__<data version>__<segment length>/`.

On the Tufts cluster, `slurm/` holds the job scripts: `submit_check.sh` (a short check), `submit_tuning.sh` (choose the
learners' settings), then `submit_all.sh` (all 18 runs). Each run saves a filled-in copy of its notebook, with figures, in its results folder.

`results/README.md` maps every results folder; earlier designs are in `results/archive/`.

## References

[1] R. Kothari, Z. Yang, C. Kanan, R. Bailey, J. B. Pelz, and G. J. Diaz, "Gaze-in-wild: A dataset for studying
eye and head coordination in everyday activities," *Sci. Rep.*, vol. 10, Art. no. 2539, 2020,
doi: 10.1038/s41598-020-59251-5.

[2] M. Meier and C. Holz, "BMAR: Barometric and motion-based alignment and refinement for offline signal
synchronization across devices," *Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*,
doi: 10.1145/3596268.

[3] F. Wolling, D. Kostolani, P. Trollmann, and F. Michahelles, "Impact of time discrepancies on machine learning
performance for multi-wearable human activity recognition," in *Proc. ACM Int. Symp. Wearable Comput. (ISWC)*,
2025, pp. 98-105, doi: 10.1145/3715071.3750419.

[4] M. Liu, D. Geißler, S. Bian, B. Zhou, and P. Lukowicz, "Assessing the impact of sampling irregularity in time
series data: Human activity recognition as a case study," arXiv:2501.15330, 2025.
