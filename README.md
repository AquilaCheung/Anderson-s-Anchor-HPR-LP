# Protected Anderson restart acceleration for HPR-LP

This repository contains one Anderson acceleration variant for HPR-LP:
**true-residual-guarded Anderson restart with memory `m = 5`**.
There is no predicted-residual or low-cost acceptance mode.

## Algorithm

At a restart checkpoint, let `F` be the base HPR mapping and let
`g(w) = F(w) - w` be the joint primal-dual fixed-point residual.

The history stores the last `m = 5` actually selected restart points and
their true residuals. With the oldest point as the base, the code builds
four state-difference columns `DW` and four true-residual-difference
columns `DG`. It solves

```text
min_alpha ||g_current + DG alpha||_2^2 + rho ||alpha||_2^2
```

and constructs

```text
w_AA = w_current + beta DW alpha.
```

The implementation then evaluates the **true** map `F(w_AA)` and accepts
the candidate only when

```text
||F(w_AA) - w_AA||_M < ||F(w_current) - w_current||_M.
```

Otherwise it falls back to the ordinary Halpern restart point. Only the
selected point and its true residual are appended to history.

The supported `restart_mode` values are:

- `halpern`: ordinary HPR-LP restart;
- `anderson_guarded`: the guarded `m = 5` method above.

Unsupported modes raise an error. The default Anderson memory is five.
The first five eligible restart points are a warm-up. Each costs one
mapping call (`F(w_current)`); every later eligible restart costs two
(the current point and the Anderson candidate). The reported
`restart_map_calls` counts these calls inside the candidate routine.
Rejected candidates still incur both calls.

## Verification

Run the six unit tests with:

```text
python -m unittest discover -s tests -v
```

The tests verify the four nonzero `m = 5` difference directions, warm-up
behavior, true-residual acceptance and rejection, actual mapping counts,
and the default memory.

## Held-out experiment

Run each 64-instance batch, then combine the three disjoint batches:

```text
python experiments/anderson_experiment.py --phase holdout --seed-start 1000 --max-iter 20000 --output experiments/results_anderson_corrected/seed_1000
python experiments/anderson_experiment.py --phase holdout --seed-start 2000 --max-iter 20000 --output experiments/results_anderson_corrected/seed_2000
python experiments/anderson_experiment.py --phase holdout --seed-start 3000 --max-iter 20000 --output experiments/results_anderson_corrected/seed_3000

python experiments/combine_holdout_batches.py --inputs experiments/results_anderson_corrected/seed_1000/holdout experiments/results_anderson_corrected/seed_2000/holdout experiments/results_anderson_corrected/seed_3000/holdout --output experiments/results_anderson_corrected/combined_192
```

The combined results used in the report are under
`experiments/results_anderson_corrected/combined_192`.

## Main result

On the newly run 192 held-out instances:

| Metric | HPR-LP | Guarded Anderson, `m = 5` |
|---|---:|---:|
| Solved to `1e-8` | 191/192 | 191/192 |
| Absolute median iterations | 1640 | 1600 |
| Absolute mean iterations | 2394.1 | 2323.3 |
| Paired mean iteration ratio | 1.0000 | 0.9774 |
| Paired median iteration ratio | 1.0000 | 1.0000 |
| Wins/ties/losses | - | 93/61/38 |
| Mean actual restart mappings | 0.0 | 32.27 |
| Mean equivalent-work ratio | 1.0000 | 0.9968 |
| Median equivalent-work ratio | 1.0000 | 1.0098 |

The paired mean ratio is about 2.26% lower. Absolute mean iterations fall
by 70.7 per instance. The median paired ratio is unchanged, and after
charging actual mapping calls the mean work proxy improves only 0.32%
while its median worsens 0.98%. This is a modest average iteration
reduction, not a uniform wall-clock speedup.

The editable report is `reports/anderson_report.tex`; the compiled report
is `reports/anderson_report.pdf`.
