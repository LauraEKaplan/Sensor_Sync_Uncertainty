# Investigation: does the CNN learn with more participants?

**Question.** In the quick run of notebook 02 (2 training participants per fold), the CNN's training loss kept
falling while its validation loss stayed flat and noisy: what it learned barely carried over to a new person.
Is that a lack of data, or a limit of the approach?

**How we check.** One fold of notebook 02 with every participant available for training (test participant 1,
one participant set aside for validation, the rest for training), before committing hours to a full run.
To keep memory low: 1 network instead of 3, 30 random delays per recording instead of 100, 30 epochs.
Results are written to `results/` in this folder, so the main `results/` folder is not touched.

**What would answer the question.** If the validation loss now falls along with the training loss, more data
helps and the full run is worth it. If it stays flat and noisy, we report the CNN as it is.

## Result (7 Dec 2026, 3 minutes on our GPU)

Test participant 1; 3,556 training examples from 18 participants, 270 validation examples from 1 participant.

**More data helps.** The validation loss now falls along with the training loss (from -0.5 to about -1.6 by
epochs 14-17); in the quick run it never improved. After about epoch 20 it becomes noisier and drifts up again,
a mild sign of overfitting, so about 15-20 epochs is enough.

Same test participant (1), quick run vs this run:

| | Quick run (2 training participants) | This run (18 training participants) |
|---|---|---|
| Typical miss inside the training range | 9.4 ms | 6.1 ms |
| Estimate at an added delay of -100 / +100 ms | about -62 / +72 ms (pulled toward 0) | -98.5 / +95.9 ms |
| Coverage of 95% error bars, inside / outside the training range | (quick run, all 4 participants) 86% / 13% | 71% / 6% |
| Median width of the 95% error bar, inside the range | (quick run, all 4 participants) 68 ms | 22 ms |

- Inside the training range the CNN is now accurate right up to the edges, and its error bars are about 3 times
  narrower, but too narrow (71% coverage instead of 95%). This run used 1 network, so it has no ensemble
  disagreement to widen them.
- Outside the training range it still cannot answer beyond what it was taught (+300 ms comes out as about
  +114 ms, -300 ms as about -178 ms), and its narrow error bars almost never contain the true delay (6%).
  More data made the extrapolation failure in our hypothesis clearer, not smaller.

Caveat: one fold, one test participant (61 test cases), one network.

**Decision this supports:** the full run of notebook 02 is worth doing. Timing from this run: about 3 minutes
per network per fold at 30 delays per recording and 30 epochs, so 10 folds x 3 networks is roughly 1.5 hours.
