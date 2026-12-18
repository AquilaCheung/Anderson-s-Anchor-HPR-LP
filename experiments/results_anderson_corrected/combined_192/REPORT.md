# Anderson restart acceleration

Anderson candidates are built at restart checkpoints from primal-dual residual differences. The guarded version accepts a candidate only when its fixed-point residual is smaller than the current restart candidate.

- Phase: holdout-combined.
- Instances: 192.
- Restart check interval: 20.
- Primary metric: outer iterations to KKT `1e-8`.
- Effective-work diagnostic: outer iterations plus restart candidate map evaluations.

| Method | Solved | Median iter ratio | Mean iter ratio | Median effective ratio | Mean effective ratio | Wins/Ties/Losses |
|---|---:|---:|---:|---:|---:|---:|
| HPR-LP | 191/192 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0/192/0 |
| AA-I guarded m=5 | 191/192 | 1.0000 | 0.9774 | 1.0098 | 0.9968 | 93/61/38 |

The best non-baseline method by outer iterations was `AA-I guarded m=5` with median ratio `1.0000`, mean ratio `0.9774`, and mean effective ratio `0.9968`.

A candidate is a genuine work improvement only if the effective ratio is also below 1.