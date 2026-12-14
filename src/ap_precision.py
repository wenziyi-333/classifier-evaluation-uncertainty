"""Explore AP precision at fixed credit prevalence using stratified resampling."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SIZES = (500, 1000, 2000, 5000, 10000, 16000)
REPEATS = 500


def main():
    rng = np.random.default_rng(4821)
    rows = []
    for model in ('Logistic', 'MLP'):
        with np.load(OUT / f'Credit_42_{model}.npz') as obj:
            y = obj['y']
            score = obj['prob'][:, 1]
        positives = np.flatnonzero(y == 1)
        negatives = np.flatnonzero(y == 0)
        prevalence = len(positives) / len(y)
        for n in SIZES:
            positive_n = round(n * prevalence)
            values = []
            for _ in range(REPEATS):
                idx = np.r_[rng.choice(positives, positive_n, replace=True),
                            rng.choice(negatives, n - positive_n, replace=True)]
                values.append(average_precision_score(y[idx], score[idx]))
            lo, hi = np.quantile(values, [.025, .975])
            rows.append({'model': model, 'n': n, 'positive_n': positive_n,
                         'prevalence': prevalence, 'ap_low': lo, 'ap_high': hi,
                         'ap_width': hi - lo, 'resamples': REPEATS})
    pd.DataFrame(rows).to_csv(OUT / 'ap_precision.csv', index=False)
    print('AP precision results saved')


if __name__ == '__main__':
    main()
