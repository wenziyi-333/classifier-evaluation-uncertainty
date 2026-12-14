"""Check saved predictions, splits and summary tables against the stored arrays."""
from pathlib import Path

import numpy as np
import pandas as pd

from infer_utils import metric, mcnemar


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SEEDS = (42, 43, 44, 45, 46)
METRICS = ('Accuracy', 'Macro-F1', 'AUC', 'AP', 'Kappa')


def close(actual, expected):
    if not np.isclose(actual, expected, rtol=0, atol=1e-10):
        raise AssertionError(f'{actual} differs from {expected}')


def main():
    metrics = pd.read_csv(OUT / 'all_seed_metrics.csv')
    comparisons = pd.read_csv(OUT / 'comparisons.csv')
    main_ci = pd.read_csv(OUT / 'main_ci.csv')
    diagnostics = pd.read_csv(OUT / 'class_diagnostics.csv')
    if len(metrics) != 20 or len(comparisons) != 10 or len(main_ci) != 16:
        raise AssertionError('Unexpected number of result rows')

    for dataset, n in (('FashionMNIST', 10000), ('Credit', 6000)):
        with np.load(OUT / ('split_fashion.npz' if dataset == 'FashionMNIST' else 'split_credit.npz')) as split:
            train, val, test = (split[k] for k in ('train', 'val', 'test'))
            overlap = len(set(train) & set(val))
            if dataset == 'Credit':
                overlap += len(set(train) & set(test)) + len(set(val) & set(test))
            if len(test) != n or overlap:
                raise AssertionError(f'Invalid split: {dataset}')
        reference_y = reference_index = None
        selected = {}
        for seed in SEEDS:
            for model in ('Logistic', 'MLP'):
                with np.load(OUT / f'{dataset}_{seed}_{model}.npz') as obj:
                    y, pred, prob, index = (obj[k] for k in ('y', 'pred', 'prob', 'index'))
                if len(y) != n or len(index) != n or not np.array_equal(index, test):
                    raise AssertionError(f'Index mismatch: {dataset} {seed} {model}')
                if reference_y is None:
                    reference_y, reference_index = y, index
                if not np.array_equal(y, reference_y) or not np.array_equal(index, reference_index):
                    raise AssertionError(f'Pairing mismatch: {dataset} {seed} {model}')
                if prob.shape != (n, 10 if dataset == 'FashionMNIST' else 2):
                    raise AssertionError('Probability shape mismatch')
                if not np.allclose(prob.sum(axis=1), 1, atol=1e-5) or not np.array_equal(pred, prob.argmax(axis=1)):
                    raise AssertionError('Predictions and probabilities disagree')
                row = metrics[(metrics.dataset == dataset) & (metrics.seed == seed) & (metrics.model == model)]
                if len(row) != 1:
                    raise AssertionError('Missing or duplicated metric row')
                for name in METRICS:
                    close(metric(y, pred, prob, name), row.iloc[0][name])
                if seed == 42:
                    selected[model] = (y, pred, prob)
                    for name in METRICS[:4]:
                        ci = main_ci[(main_ci.dataset == dataset) & (main_ci.model == model) & (main_ci.metric == name)]
                        if len(ci) != 1:
                            raise AssertionError('Missing CI row')
                        close(metric(y, pred, prob, name), ci.iloc[0]['estimate'])

        y, pa, qa = selected['Logistic']
        _, pb, qb = selected['MLP']
        b, c, statistic, p, effect = mcnemar(y, pa, pb)
        acc = comparisons[(comparisons.dataset == dataset) & (comparisons.metric == 'Accuracy')].iloc[0]
        for key, value in (('b', b), ('c', c), ('statistic', statistic), ('p_raw', p), ('effect', effect)):
            close(acc[key], value)
        for name in METRICS[1:4]:
            row = comparisons[(comparisons.dataset == dataset) & (comparisons.metric == name)].iloc[0]
            close(row['effect'], metric(y, pb, qb, name) - metric(y, pa, qa, name))

        target_class = 6 if dataset == 'FashionMNIST' else 1
        if dataset == 'Credit' and int((y == 1).sum()) != 1327:
            raise AssertionError('Unexpected number of positive credit cases')
        for model, (_, pred, _) in selected.items():
            row = diagnostics[(diagnostics.dataset == dataset) & (diagnostics.model == model)].iloc[0]
            for key, value in (('tp', ((y == target_class) & (pred == target_class)).sum()),
                               ('fp', ((y != target_class) & (pred == target_class)).sum()),
                               ('fn', ((y == target_class) & (pred != target_class)).sum())):
                close(row[key], value)
    print('Saved results verified')


if __name__ == '__main__':
    main()
