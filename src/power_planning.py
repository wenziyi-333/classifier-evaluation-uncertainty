"""Plug-in McNemar power under independent draws from observed paired outcomes."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SIZES = (100, 200, 500, 1000, 2000, 5000, 10000, 15700, 20000)
REPEATS = 20000


def main():
    comparisons = pd.read_csv(OUT / 'comparisons.csv')
    rows = []
    rng = np.random.default_rng(2026)
    for dataset in ('FashionMNIST', 'Credit'):
        row = comparisons[(comparisons.dataset == dataset) & (comparisons.metric == 'Accuracy')].iloc[0]
        with np.load(OUT / f'{dataset}_42_Logistic.npz') as obj:
            pool_size = len(obj['y'])
        b_rate, c_rate = row.b / pool_size, row.c / pool_size
        for n in SIZES:
            counts = rng.multinomial(n, [b_rate, c_rate, 1 - b_rate - c_rate], size=REPEATS)
            b, c = counts[:, 0], counts[:, 1]
            p = np.minimum(1, 2 * binom.cdf(np.minimum(b, c), b + c, .5))
            rows.append({'dataset': dataset, 'n': n, 'b_rate': b_rate, 'c_rate': c_rate,
                         'estimated_power': np.mean(p < .05), 'simulations': REPEATS,
                         'alpha': .05})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'power_planning.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.6, 3.9), layout='constrained')
    for name, part in df.groupby('dataset'):
        ax.plot(part.n, part.estimated_power, 'o-', label=name, linewidth=1.8, markersize=4)
    ax.axhline(.8, color='.35', linestyle='--', linewidth=1, label='80% target')
    ax.set(xlabel='Independent test sample size n', ylabel='Estimated McNemar power',
           xscale='log', ylim=(0, 1.04))
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
    fig.savefig(OUT / 'power_planning.png', dpi=220)
    plt.close(fig)
    print('Power planning results saved')


if __name__ == '__main__':
    main()
