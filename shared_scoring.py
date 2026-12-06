"""
shared_scoring.py — how we judge every technique, and the figures we draw for each.

All three techniques hand their results over in the same table format (one row per
segment, added delay and technique), so the same code scores and plots all of them.

What we measure
---------------
    Accuracy   how far the estimated delay is from the delay we added
    Coverage   how often an error bar contains the delay we added.
               A 95% error bar should contain it 95% of the time.
    Width      how wide the error bars are (narrower is better, but only if coverage is right)

A note on words: in our course notes, "calibration" means estimating a model's
parameters from data. Fitting the gain and delay IS calibration in that sense.
The proposal used "well-calibrated" for error bars with the right coverage; here we
call that property "coverage" to keep the two ideas apart.

The estimates table (one row per estimate)
------------------------------------------
    participant, trial, segment_index, added_delay_seconds, technique,
    estimated_delay_seconds, selected_sample_count, fold (-1 if nothing was trained),
    lower_<level>_seconds, upper_<level>_seconds  for each level in ERROR_BAR_LEVELS
    (left empty for a technique that gives no error bar)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_prep import TRAINING_DELAY_RANGE_SECONDS

# Error-bar levels we record for every estimate. 0.95 is the one we report most.
ERROR_BAR_LEVELS = (0.50, 0.68, 0.80, 0.90, 0.95, 0.99)
MAIN_LEVEL = 0.95


def lower_column(level: float) -> str:
    return f"lower_{round(level * 100)}_seconds"


def upper_column(level: float) -> str:
    return f"upper_{round(level * 100)}_seconds"


# =============================================================================
# Turning a technique's uncertainty into error bars
# =============================================================================

def error_bars_from_probabilities(candidate_delays_seconds, probabilities) -> dict:
    """Central error bars from a probability for each candidate delay (a posterior).

    For level 0.95 we cut 2.5% of the probability off each end.
    """
    candidate_delays_seconds = np.asarray(candidate_delays_seconds)
    cumulative = np.cumsum(probabilities) / np.sum(probabilities)
    last_index = len(candidate_delays_seconds) - 1
    error_bars = {}
    for level in ERROR_BAR_LEVELS:
        tail = (1 - level) / 2
        lower_index = min(int(np.searchsorted(cumulative, tail)), last_index)
        upper_index = min(int(np.searchsorted(cumulative, 1 - tail)), last_index)
        error_bars[lower_column(level)] = float(candidate_delays_seconds[lower_index])
        error_bars[upper_column(level)] = float(candidate_delays_seconds[upper_index])
    return error_bars


def error_bars_from_normal(mean_seconds: float, standard_deviation_seconds: float) -> dict:
    """Central error bars for a normal distribution (for techniques that predict a mean and a spread)."""
    from scipy.stats import norm

    error_bars = {}
    for level in ERROR_BAR_LEVELS:
        half_width = norm.ppf(0.5 + level / 2) * standard_deviation_seconds
        error_bars[lower_column(level)] = mean_seconds - half_width
        error_bars[upper_column(level)] = mean_seconds + half_width
    return error_bars


def no_error_bars() -> dict:
    """For a technique that only gives a single best guess."""
    return {column(level): np.nan for level in ERROR_BAR_LEVELS for column in (lower_column, upper_column)}


# =============================================================================
# Scores
# =============================================================================

def has_error_bars(estimates: pd.DataFrame) -> bool:
    return estimates[lower_column(MAIN_LEVEL)].notna().all()


def coverage(estimates: pd.DataFrame, level: float = MAIN_LEVEL) -> float:
    """Fraction of estimates whose error bar contains the delay we added."""
    inside = ((estimates[lower_column(level)] <= estimates.added_delay_seconds)
              & (estimates.added_delay_seconds <= estimates[upper_column(level)]))
    return float(inside.mean())


def error_bar_width_seconds(estimates: pd.DataFrame, level: float = MAIN_LEVEL) -> pd.Series:
    return estimates[upper_column(level)] - estimates[lower_column(level)]


def score_summary(estimates: pd.DataFrame, group_by: list) -> pd.DataFrame:
    """One row per group: how many estimates, accuracy in milliseconds, coverage and width."""
    rows = []
    for group_values, group in estimates.groupby(group_by):
        group_values = group_values if isinstance(group_values, tuple) else (group_values,)
        error_ms = (group.estimated_delay_seconds - group.added_delay_seconds) * 1000
        row = dict(zip(group_by, group_values))
        row.update({
            "estimates": len(group),
            "mean_error_ms": error_ms.mean(),
            "median_absolute_error_ms": error_ms.abs().median(),
            "mean_absolute_error_ms": error_ms.abs().mean(),
        })
        if has_error_bars(group):
            row["coverage_of_95_error_bar"] = coverage(group, MAIN_LEVEL)
            row["median_95_error_bar_width_ms"] = error_bar_width_seconds(group).median() * 1000
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# =============================================================================
# The four standard figures (same for every technique)
# =============================================================================

def _shade_training_range(axis, show: bool, horizontal: bool = True) -> None:
    if show:
        low, high = np.array(TRAINING_DELAY_RANGE_SECONDS) * 1000
        axis.axvspan(low, high, color="0.92", zorder=0,
                     label="delays seen in training (learned techniques only)")


def plot_accuracy(estimates: pd.DataFrame, show_training_range: bool = False):
    """Figure A: how close are the estimates to the delay we added?"""
    figure, axis = plt.subplots(figsize=(6.5, 5))
    _shade_training_range(axis, show_training_range)

    # Techniques that share the same best guesses (e.g. one model with two kinds of error bar)
    # are drawn once, with their names joined.
    distinct_estimates = {}
    for technique, group in estimates.groupby("technique", sort=False):
        values = group.sort_values(["participant", "trial", "segment_index", "added_delay_seconds"])
        values = values.estimated_delay_seconds.to_numpy()
        for shown_technique, shown_values in distinct_estimates.items():
            if len(shown_values) == len(values) and np.allclose(shown_values, values):
                shared_name = shown_technique.split(",")[0]
                merged_name = (shared_name if technique.split(",")[0] == shared_name
                               else f"{shown_technique} / {technique}")
                distinct_estimates[merged_name] = distinct_estimates.pop(shown_technique)
                break
        else:
            distinct_estimates[technique] = values

    shown_names = list(distinct_estimates)
    for position, label in enumerate(shown_names):
        group = estimates[estimates.technique.str.startswith(label.split(" / ")[0])]
        group = group[group.technique == group.technique.iloc[0]]
        by_delay = group.groupby("added_delay_seconds").estimated_delay_seconds
        sideways_ms = (position - (len(shown_names) - 1) / 2) * 6     # small sideways nudge so bars do not overlap
        added_ms = np.array(list(by_delay.groups.keys())) * 1000 + sideways_ms
        median_ms = by_delay.median().to_numpy() * 1000
        low_ms = by_delay.quantile(0.10).to_numpy() * 1000
        high_ms = by_delay.quantile(0.90).to_numpy() * 1000
        axis.errorbar(added_ms, median_ms, yerr=[median_ms - low_ms, high_ms - median_ms],
                      fmt="o-", ms=4, capsize=3, label=label)
    limits = np.array([-450, 450])
    axis.plot(limits, limits, "k--", lw=0.8, label="perfect estimate")
    axis.set_xlim(limits); axis.set_ylim(limits)
    axis.set_xlabel("Delay we added to the head signal (ms)")
    axis.set_ylabel("Delay the technique estimated (ms)\ndot = median, bar = middle 80% of estimates")
    axis.set_title("How close are the estimates to the delay we added?")
    axis.legend(fontsize=8, loc="upper left")
    return figure


def plot_coverage_by_delay(estimates: pd.DataFrame, level: float = MAIN_LEVEL,
                           show_training_range: bool = False):
    """Figure B: how often does the error bar contain the delay we added?"""
    figure, axis = plt.subplots(figsize=(6.5, 3.5))
    _shade_training_range(axis, show_training_range)
    for technique, group in estimates.groupby("technique", sort=False):
        if not has_error_bars(group):
            continue
        by_delay = [(delay * 1000, coverage(rows, level)) for delay, rows in group.groupby("added_delay_seconds")]
        axis.plot(*zip(*by_delay), "o-", label=technique)
    axis.axhline(level, color="k", ls="--", lw=0.8, label=f"target: {level:.0%} of error bars")
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Delay we added to the head signal (ms)")
    axis.set_ylabel(f"Share of {level:.0%} error bars\ncontaining the added delay")
    axis.set_title(f"How often does the {level:.0%} error bar contain the delay we added?")
    axis.legend(fontsize=8)
    return figure


def plot_reliability(estimates: pd.DataFrame):
    """Figure C: are the error bars the right size at every level?"""
    figure, axis = plt.subplots(figsize=(4.8, 4.8))
    for technique, group in estimates.groupby("technique", sort=False):
        if not has_error_bars(group):
            continue
        observed = [coverage(group, level) for level in ERROR_BAR_LEVELS]
        axis.plot(ERROR_BAR_LEVELS, observed, "o-", label=technique)
    axis.plot([0, 1], [0, 1], "k--", lw=0.8, label="honest error bars")
    axis.set_xlim(0.45, 1.0); axis.set_ylim(0, 1)
    axis.set_xlabel("Error-bar level we asked for\n(e.g. 0.95 = a 95% error bar)")
    axis.set_ylabel("Share of error bars that\ncontained the added delay")
    axis.set_title("Are the error bars the right size at every level?\n(below the line = too narrow)")
    axis.legend(fontsize=8)
    return figure


def plot_error_bar_width(estimates: pd.DataFrame, level: float = MAIN_LEVEL,
                         show_training_range: bool = False):
    """Figure D: how wide are the error bars?"""
    figure, axis = plt.subplots(figsize=(6.5, 3.5))
    _shade_training_range(axis, show_training_range)
    for technique, group in estimates.groupby("technique", sort=False):
        if not has_error_bars(group):
            continue
        widths = group.assign(width_ms=error_bar_width_seconds(group, level) * 1000)
        by_delay = widths.groupby("added_delay_seconds").width_ms.median()
        axis.plot(by_delay.index * 1000, by_delay.to_numpy(), "o-", label=technique)
    axis.set_yscale("log")
    axis.set_xlabel("Delay we added to the head signal (ms)")
    axis.set_ylabel(f"Median width of the\n{level:.0%} error bar (ms, log scale)")
    axis.set_title(f"How wide are the {level:.0%} error bars?")
    axis.legend(fontsize=8)
    return figure
