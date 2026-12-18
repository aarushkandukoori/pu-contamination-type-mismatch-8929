# When unlabeled contamination includes anomaly types the labels never show

On synthetic 2-D data, the demo shows that subtracting labeled anomalies to estimate the normal-data loss keeps a center-based detector near the true normal mean only when the hidden anomalies are the same type as the labeled ones.

Inspired by Takahashi et al., Deep positive-unlabeled anomaly detection for contaminated unlabeled data (arXiv:2405.18929). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/pu-contamination-type-mismatch-8929/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Contaminated share of unlabeled data (fraction) | 0.2 |
| Labeled type-A anomalies (count) | 50 |
| Center offset, weight 0, no unseen type (distance) | 0.8008 |
| Center offset, weight 0, all unseen type (distance) | 0.5676 |
| Center offset, total-rate weight, no unseen (distance) | 0.0371 |
| Center offset, total-rate weight, all unseen (distance) | 1.5807 |
| Closed-form offset, total-rate weight, all unseen | 1.5811 |
| Center offset, type-A-rate weight, half unseen (distance) | 0.3089 |
| AUC vs type B, center at true normal mean | 0.9781 |
| AUC vs type B, weight 0, all unseen type | 0.8797 |
| AUC vs type B, total-rate weight, all unseen | 0.3943 |
| AUC vs type A, total-rate weight, all unseen | 0.9998 |

- In this toy run, with no unseen anomaly type (rho = 0), subtracting labeled anomalies at the total contamination rate kept the learned center close to the true normal mean (offset 0.037), while treating all unlabeled data as normal left it at an offset of 0.801.
- When all of the contamination was the unseen type B (rho = 1), subtracting at the total rate pushed the center to an offset of 1.581, matching the closed-form prediction of 1.581.
- In that same setting, the AUC for normal vs type B fell to 0.394, compared with 0.978 when the center sits at the true normal mean, while the AUC for normal vs type A stayed at 1.000.
- Subtracting only at the type-A rate gave a smaller drift at rho = 0.50 (offset 0.309 vs 0.780 for the total rate) and an AUC vs type B of 0.944 vs 0.825.
- At rho = 1 the type-A-rate weight becomes zero, so it matches treating unlabeled data as normal (offset 0.568, AUC vs type B 0.880).

## Limits

- This is a toy illustration on synthetic 2-D Gaussian data that the code generates, with a simple distance-to-center detector. It is not the paper's data, model or method.
- It is not a test of the paper's method and does not confirm or refute any published result. Results are averages over a modest number of repeats of one small setup.
- The weight that subtracts only at the type-A rate uses the true unseen share rho, which a real user would not know.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
