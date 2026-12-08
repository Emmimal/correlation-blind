# CorrelationBlind

**Can two datasets have identical correlation matrices but produce completely different neural networks?**

CorrelationBlind is a small, reproducible experiment. It builds five datasets whose training-set
Pearson correlation matrices over `(x1, x2, y)` are identical to floating-point precision, trains the
same neural network on each, and measures how much the learning problems still differ, both in
predictive accuracy and inside the network (linear CKA on hidden layers).

Article: *[add link after publication]*

## Main results

Numbers below come from the default full run: 5 data draws x 5 initialization seeds x 5 datasets
(125 networks), 200 epochs, 4,000 training and 20,000 test samples per draw.

**The matching works.** Across all 25 generated training sets, the worst difference between a
training correlation matrix and the target is 2.50e-16, and the worst difference between any two
datasets is 3.33e-16. Independent test samples, pushed through the frozen training transform,
deviate by up to 0.043 (ordinary sampling error).

**Accuracy differs a lot** (mean test accuracy, %). The MLP figures are means over 25 networks per
dataset; the baseline figures are means over the 5 data draws.

| Dataset | MLP | Logistic regression | Decision tree | RBF SVM |
|---|---|---|---|---|
| Gaussian | 66.3 | 66.6 | 64.8 | 66.6 |
| XOR-like | 99.0 | 63.3 | 99.8 | 96.9 |
| Rings | 95.3 | 61.9 | 94.4 | 95.4 |
| Clusters | 88.5 | 53.6 | 87.6 | 88.5 |
| Heavy-tailed | 72.0 | 69.5 | 71.3 | 72.0 |

The MLP spread across datasets is 32.6 points; the largest seed-driven standard deviation (data draw
or initialization) is 1.2 points. For the Gaussian dataset the Bayes-optimal accuracy is 66.28%
(`gaussian_bayes_accuracy()`), so the MLP is at the ceiling there. That ceiling applies to the
Gaussian construction only; it is not a general limit implied by the correlation matrix.

**Representations separate in the second hidden layer** (linear CKA, pooled probe set).

| Pair type | Layer 1 | Layer 2 |
|---|---|---|
| Same data sample, different initialization | 0.925 | 0.862 |
| Same dataset, different data draw | 0.935 | 0.869 |
| Different datasets | 0.916 | 0.562 |

Rings drives most of the layer-2 gap (CKA with the other datasets 0.29 to 0.38). XOR-like networks
are only slightly more similar to each other (0.72) than to Gaussian networks (0.71).

## Quick start

```bash
git clone https://github.com/<your-username>/correlation-blind.git
cd correlation-blind
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_experiment.py --quick           # about one minute, smoke test only
python run_experiment.py                   # full run, writes ./results
python run_experiment.py --figure_only     # only the five-panel main figure
```

Tested with Python 3.12. If installing scientific packages fails on a very new Python version,
use 3.12 or 3.13.

Useful options: `--data_seeds`, `--init_seeds`, `--epochs`, `--n_train`, `--n_test`, `--jobs`,
`--out`. For example, `--data_seeds 25 --init_seeds 1` is a cheap robustness check on data-draw
variation, because initialization noise is much smaller than data-draw noise here.

## What the run produces

| File | Contents |
|---|---|
| `results/results_summary.txt` | Everything printed to the console, including a "key numbers" block |
| `results/tables/pearson_matched.csv` | The matched correlation matrices |
| `results/tables/beyond_correlation.csv` | Spearman, mutual information and kurtosis per dataset |
| `results/tables/summary_by_dataset.csv` | MLP and baseline accuracy, with 95% CIs across data draws |
| `results/tables/cka_*.csv` | CKA within versus between datasets, and dataset-pair matrices |
| `results/tables/dial.csv` | The mixing-parameter experiment |
| `results/fig0` to `fig9` | Main figure, datasets, matrices, accuracy, loss curves, boundaries, CKA, network map, dial |

## How it works

Each dataset is built as `X = Z W + mu * y`:

1. `Z` is a raw two-dimensional class-conditional geometry (Gaussian, XOR-like, rings, clusters,
   or heavy-tailed), centred within each class so it is exactly uncorrelated with the label.
2. `W` is a linear map fitted on the **training** sample that whitens `Z` and recolours it to the
   residual covariance required by the target matrix.
3. `mu * y` is the class-dependent shift that sets the feature-label correlations.

The target correlations are 0.2 between the two features and 0.3 between each feature and the
label. A pure XOR pattern is avoided on purpose: it has about zero feature-label correlation, so
every dataset sharing that matrix would carry no linear signal. The map and class means are frozen
after fitting, and the test sample is an independent draw pushed through the same transform.

Evaluation uses an MLP (two hidden layers of 32 ReLU units, Adam, learning rate 0.001, batch size
128, 200 epochs, not tuned) and three baselines (logistic regression, decision tree, RBF SVM; tree
and SVM settings chosen by 3-fold cross-validation on training data only). Representations are
compared with linear CKA on two probe sets (a pooled sample of real test points and a regular grid),
and the permutation test shuffles dataset labels at the level of whole data samples.

## Project layout

```
correlation_blind/data.py   dataset geometries, exact matching, frozen transform, Bayes ceiling
run_experiment.py           training, baselines, CKA, statistics, figures
tests/test_data.py          unit tests for the construction
results/                    outputs of the full run (see results/README.md)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests check, among other things, that every training correlation matrix matches the target to
1e-10, that all datasets share one matrix, that the test sample is not re-fitted, that generation
is deterministic, that a nonlinear model beats a linear one on the XOR-like data but not on the
Gaussian data, and that the Gaussian Bayes ceiling is 66.28%.

## Limitations

- Synthetic two-feature data: this shows that identical correlations can hide different learning
  problems, not how often that happens in real data.
- One architecture, not tuned. The MLP got no search while the tree and SVM got a small one, so
  the accuracy table is not a ranking of model families.
- CKA compares activation geometry on probe inputs. It does not compare weights, and it can be
  sensitive to outliers (see Davari et al., 2023), which matters for the heavy-tailed dataset.
- Five data draws per dataset. The `--data_seeds 25` option is there for a larger check.
- Test-set correlations match the target only approximately, by design.

## AI assistance disclosure

The experiment code and parts of the analysis plan were developed with help from an AI assistant
(Claude, from Anthropic). The author ran the experiments, checked the outputs, and wrote the
interpretation. *[Edit this paragraph so it states exactly what you did.]*

## References

1. Anscombe, F. J. (1973). Graphs in Statistical Analysis. *The American Statistician*, 27(1), 17-21.
2. Matejka, J., & Fitzmaurice, G. (2017). Same Stats, Different Graphs. *Proceedings of CHI 2017*,
   1290-1294. https://doi.org/10.1145/3025453.3025912
3. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of Neural Network
   Representations Revisited. *ICML 2019*, PMLR 97:3519-3529.
   https://proceedings.mlr.press/v97/kornblith19a.html
4. Davari, M., Horoi, S., Natik, A., Lajoie, G., Wolf, G., & Belilovsky, E. (2023). Reliability of
   CKA as a Similarity Measure in Deep Learning. *ICLR 2023*. https://arxiv.org/abs/2210.16156
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.

## License

MIT. See `LICENSE`.
