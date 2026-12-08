# Results

Each technique notebook saves one folder per setting: `<condition>__<timing error>__<data version>__<segment length>`.
Every folder holds `figures/`, `tables/` and the filled-in notebook (`*_executed.ipynb`, figures inline).
A rerun replaces its own folder.

| Folder | What it holds |
|---|---|
| `01_physics_vor_fit/` | Reflex equation: 6 folders (conditions A and B × offset, skew, jitter) |
| `02_cnn_offset/` | CNN trained on delays 0-0.2 s (tests what happens beyond practice): 6 folders |
| `02_cnn_offset/*__trained_0-1s/` | CNN trained on every delay, 0-1 s (the main comparison): 6 folders |
| `03_neural_operator/` | Fourier neural operator: 6 folders |
| `04_compare_methods/` | All techniques side by side: the final tables and figures |
| `robustness_checks/` | Side runs, summarised: a repeat with new random draws, and a different CNN learning rate |
| `archive/` | Earlier designs, kept for the record: `fixed_delays/` (first design) and `realistic_skew_jitter/` (skew and jitter at realistic clock values, which behaved like offset) |

The estimates behind every table (`for_later_notebooks/*.parquet`) are too large for GitHub; rerun a notebook to rebuild them.
