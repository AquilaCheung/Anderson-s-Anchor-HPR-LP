# Anderson restart acceleration

Anderson candidates are built at restart checkpoints from primal-dual residual differences. The guarded version accepts a candidate only when its fixed-point residual is smaller than the current restart candidate.

- Phase: holdout.
- Instances: 64.
- Restart check interval: 20.
- Primary metric: outer iterations to KKT `1e-8`.
- Effective-work diagnostic: outer iterations plus restart candidate map evaluations.

| Method | Solved | Median iter ratio | Mean iter ratio | Median effective ratio | Mean effective ratio | Wins/Ties/Losses |
|---|---:|---:|---:|---:|---:|---:|
| HPR-LP | 64/64 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0/64/0 |
| AA-I guarded m=5 | 64/64 | 1.0000 | 0.9654 | 1.0140 | 0.9857 | 29/20/15 |

The best non-baseline method by outer iterations was `AA-I guarded m=5` with median ratio `1.0000`, mean ratio `0.9654`, and mean effective ratio `0.9857`.

A candidate is a genuine work improvement only if the effective ratio is also below 1.