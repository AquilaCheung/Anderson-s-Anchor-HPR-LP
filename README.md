# Guarded Anderson Acceleration for Restarted HPR-LP

Code and data for the paper `Guarded Anderson Acceleration for Restarted HPR-LP`.

## Method

- History length: `m = 5`
- Four residual and state difference directions
- Tikhonov regularization: `rho = 1e-10`
- Damping: `beta = 1`
- Restart modes: `halpern` and `anderson_guarded`
- A candidate is accepted only if its true HPR metric residual is smaller than the current residual

## Tests

```text
python -m unittest discover -s tests -v
```

## Report experiments

Run the three 64-instance batches and combine them:

```text
python experiments/anderson_experiment.py --phase holdout --seed-start 1000 --output experiments/results_batches/seed_1000
python experiments/anderson_experiment.py --phase holdout --seed-start 2000 --output experiments/results_batches/seed_2000
python experiments/anderson_experiment.py --phase holdout --seed-start 3000 --output experiments/results_batches/seed_3000
python experiments/combine_holdout_batches.py --inputs experiments/results_batches/seed_1000/holdout experiments/results_batches/seed_2000/holdout experiments/results_batches/seed_3000/holdout --output experiments/results_batches/combined_192
```

Build the final 192-instance results:

```text
python experiments/build_report_results.py --input experiments/results_batches/combined_192/raw_results.csv
```

Run the hard instance diagnostic:

```text
python experiments/extended_tail_experiment.py
```

Run the 256-instance hybrid stress test:

```text
python experiments/hybrid_extended_experiment.py
python experiments/hybrid_profile_analysis.py
```

Final data:

- `experiments/results_report_final/main_192_raw.csv`
- `experiments/results_report_final/main_192_summary.json`
- `experiments/results_report_final/tail_results.csv`
- `experiments/results_hybrid_256/raw_results.csv`
- `experiments/results_hybrid_256/instance_comparison.csv`
- `experiments/results_hybrid_256/summary.json`
- `experiments/results_hybrid_256/profile_summary.json`

