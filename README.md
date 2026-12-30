# A fair race between classic and deep survival models

Do deep learning models predict survival better than classic ones when both get the same data, the same tuning budget and the same scoring? We compared four models on three medical datasets.

Course project for RTDS HT2026, Group 14. The [poster](poster.pdf) has the whole project on one page.

![C-index and IBS per model and dataset](results/fig_results.png)

## Result

Neither deep model beat a tuned random survival forest (RSF).

- **DeepHit** ranks patients about as well as RSF. Its C-index is 0.005 higher on average, which is not significant (p = 0.61). Its probabilities are worse: IBS is 0.010 higher (p = 0.001), and it fails the calibration test on all 5 SUPPORT splits.
- **DeepSurv** is behind RSF on both: C-index 0.013 lower (p = 0.008), IBS 0.003 higher (p = 0.005).
- **RSF** has the lowest mean IBS on all three datasets.
- **Calibration:** out of 15 test runs each, the number that failed the D-calibration test (p < 0.05) was 0 for CoxPH, 1 for RSF, 4 for DeepSurv and 10 for DeepHit.

Mean over 5 splits, C-index (higher is better) / IBS (lower is better):

| Model | GBSG | METABRIC | SUPPORT |
|---|---|---|---|
| CoxPH | 0.659 / 0.185 | 0.640 / 0.172 | 0.577 / 0.202 |
| RSF | **0.670** / **0.179** | 0.659 / **0.171** | 0.633 / **0.187** |
| DeepSurv | 0.668 / 0.181 | 0.641 / 0.175 | 0.615 / 0.188 |
| DeepHit | **0.670** / 0.190 | **0.668** / 0.178 | **0.638** / 0.197 |

The p-values come from paired Wilcoxon signed-rank tests against RSF over 15 pairs (3 datasets x 5 splits), Bonferroni-corrected for 4 tests. Standard deviations and calibration results are in [`results/summary_table.csv`](results/summary_table.csv).

## What makes it fair

- **Same splits.** Five 70/10/20 train/validation/test splits per dataset, stratified on the event and saved in `splits/`. Scaling is fitted on the training rows only.
- **Same tuning budget.** 20 random tries per model, dataset and split, picked on validation C-index. That is 1,200 tries in total. The best setting is retrained and scored once on the test set.
- **Same scoring.** Every model outputs a survival table that goes through `evaluate.py`: time-dependent C-index (Antolini), integrated Brier score with censoring weights (IBS), and D-calibration.

## Data

Loaded through [pycox](https://github.com/havakv/pycox).

| Dataset | Patients |
|---|---|
| GBSG | 2,232 |
| METABRIC | 1,904 |
| SUPPORT | 8,873 |

## Run it

```
pip install -r requirements.txt
python classic/run_classic.py
python deep/run_deep.py
python stats.py
python make_figure.py
```

The runners skip every dataset and split already in `results/`, so a stopped run picks up where it left off. To train from scratch, delete the CSV files in `results/classic` and `results/deep` first. `make_figure.py` also needs matplotlib.

## Files

| Path | What it does |
|---|---|
| `data.py`, `splits.py` | load the datasets, scale them, make the splits |
| `classic/run_classic.py` | tune and test CoxPH and RSF |
| `deep/run_deep.py` | tune and test DeepSurv and DeepHit |
| `configs/` | search space for each model |
| `evaluate.py` | the shared scoring |
| `stats.py`, `make_figure.py` | results table, significance tests, figure |

## Limits

- The 15 pairs come from only 3 datasets, and the splits of one dataset overlap, so the p-values are optimistic.
- Models were tuned on C-index only. Tuning on IBS could change the calibration results.
- Gradient boosting is in the code but switched off, so it is not part of the comparison.

## Who did what

Muhammad Taimoor Khalid: the deep models. [Usama077](https://github.com/Usama077): the classic models. The data, splits, scoring and statistics code is shared.

## License

You're welcome to read the code and learn from it. If you'd like to use it in your own project, please send us a message first. We're happy to hear from you. The details are in the [LICENSE](LICENSE) file.
