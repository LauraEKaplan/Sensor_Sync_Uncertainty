# Results

Each technique notebook saves one folder per setting: `<condition>__<timing error>__<data version>__<segment length>`.
Every folder holds `figures/`, `tables/` and the filled-in notebook (`*_executed.ipynb`, figures inline).
A rerun replaces its own folder.

| Folder | What it holds |
|---|---|
| `01_physics_vor_fit/` | Reflex equation: 6 folders (conditions A and B × offset, skew, jitter) |
| `02_cnn_offset/` | CNN trained on delays 0-0.2 s (tests what happens beyond practice): 6 folders |
| `02_cnn_offset/*__trained_0-1s/` | CNN trained on every delay, 0-1 s (the main comparison): 6 folders |
| `02_cnn_offset/B__*__trained_0-1s__equation_moments/` | The same CNN in condition B, trained and scored on the reflex equation's moments only (like-for-like with the operator's `__equation_moments` folders): 3 folders |
| `03_neural_operator/` | Fourier neural operator: 6 folders, plus 3 condition B folders ending `__equation_moments` (trained and scored on the reflex equation's moments, for comparison with 03b) |
| `03b_response_model_ladder/` | The hybrid slot one step at a time (gain, Eq. 2 time constant, learned linear filter, operator): condition B × offset, skew, jitter; tables and figures for both moment choices (`__equation_moments`, `__every_confident_moment`) |
| `04_compare_methods/` | All techniques side by side: the final tables and figures |
| `05_misalignment_impact/` | How much a late head signal hurts a gaze-event classifier (eye only vs eye + head), with the breaking point and a Gaussian process fit |
| `06_uncertainty_aware_fusion/` | Correcting the head signal with our delay estimates, and using their error bars (rule, learned weighting, and a control) |
| `robustness_checks/` | Side runs, summarised: a repeat with new random draws, and a different CNN learning rate |
| `archive/` | Earlier designs, kept for the record: `fixed_delays/` (first design) and `realistic_skew_jitter/` (skew and jitter at realistic clock values, which behaved like offset) |

The estimates behind every table (`for_later_notebooks/*.parquet`) are too large for GitHub; rerun a notebook to rebuild them. The same applies to notebook 05's trained classifiers (`*.pt`), which notebook 06 loads.
