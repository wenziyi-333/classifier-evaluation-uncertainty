"""Show interval width, independent-sample power and fixed-pool detection."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


OUT = Path(__file__).resolve().parents[1] / 'results'


def main():
    pool = pd.read_csv(OUT / 'sample_size.csv')
    power = pd.read_csv(OUT / 'power_planning.csv')
    colors = {'FashionMNIST': '#D46B16', 'Credit': '#1871AC'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    for dataset, color in colors.items():
        a = pool[pool.dataset == dataset]
        b = power[power.dataset == dataset]
        axes[0].plot(a.n, a.wilson_width_mean, 'o-', color=color, label=dataset, markersize=4)
        axes[1].plot(b.n, b.estimated_power, 'o-', color=color, markersize=4)
        axes[1].plot(a.n, a.detection_fraction, 's:', color=color, markersize=3)
    axes[0].set(xlabel='Test sample size n', ylabel='Mean 95% Wilson CI width',
                xscale='log', title='Accuracy precision')
    axes[1].set(xlabel='Test sample size n', ylabel='Rejection probability',
                xscale='log', ylim=(0, 1.04), title='Paired McNemar comparison')
    axes[1].axhline(.8, color='.35', linestyle='--', linewidth=1)
    axes[0].legend(fontsize=8)
    axes[1].legend(handles=[Line2D([0], [0], color='black', linestyle='-', label='Independent-draw plug-in power'),
                            Line2D([0], [0], color='black', linestyle=':', label='Fixed-pool detection'),
                            Line2D([0], [0], color='.35', linestyle='--', label='80% target')],
                   fontsize=7, loc='upper left')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(OUT / 'sample_size_and_power.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Combined sample-size figure saved')


if __name__ == '__main__':
    main()
