"""Phase A: test the Gaussianity of the *selected* mass population phi_sel(m|z)
as a function of a minimum-richness cut lambda_phot >= lambda_min.

phi_sel(m|z) ∝ phi(m|z) S(m,z,theta): selecting on richness suppresses the
low-mass tail and skews the mass distribution. We measure, for the dC100 sample
at a ladder of cuts:
  - the retained fraction and N_clu;
  - the mass distribution vs a Gaussian fit (hist + Q-Q);
  - skewness, excess kurtosis, and the Shapiro-Wilk p-value.

We use the OBSERVED true masses of clusters passing each lambda_phot cut (this is
phi_sel measured directly from data, independent of any likelihood). Run for the
true-mass population once (it is the same set of clusters regardless of mass
model); the mass-model choice does not enter phi_sel.

Output: studies/richness_cut_2026_07/plots/phaseA_gaussianity.png + printed table.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from mcmc_tests.data import Data

CUTS = [0, 10, 20, 40, 60]
OUT = os.path.join(os.path.dirname(__file__), 'plots')
os.makedirs(OUT, exist_ok=True)


def main():
    # gnn_npe just to load the shared dC100 catalogue; mtrue/ell are model-agnostic
    D = Data('gnn_npe', 'dC100')
    lam = 10.0 ** D.ell           # lambda_phot
    m = D.mtrue                   # log10 M200c (true)

    print(f'full sample: N={len(m)}  '
          f'mean={m.mean():.3f} std={m.std():.3f} '
          f'skew={stats.skew(m):+.3f} kurt={stats.kurtosis(m):+.3f}')

    rows = []
    fig, axes = plt.subplots(2, len(CUTS), figsize=(3.0 * len(CUTS), 6.0))
    for j, c in enumerate(CUTS):
        sel = lam >= c
        ms = m[sel]
        frac = sel.mean()
        sk = stats.skew(ms)
        ku = stats.kurtosis(ms)            # excess
        # Shapiro is exact-ish up to N~5000; subsample if larger
        ms_sw = (ms if len(ms) <= 5000
                 else np.random.default_rng(0).choice(ms, 5000, replace=False))
        sw_p = stats.shapiro(ms_sw).pvalue
        mu_, sd_ = ms.mean(), ms.std()
        rows.append((c, len(ms), frac, mu_, sd_, sk, ku, sw_p))

        # top: histogram vs Gaussian fit
        ax = axes[0, j]
        xs = np.linspace(ms.min(), ms.max(), 200)
        ax.hist(ms, bins=40, density=True, color='C0', alpha=0.55)
        ax.plot(xs, stats.norm(mu_, sd_).pdf(xs), 'k-', lw=1.3)
        ax.set_title(f'$\\lambda_{{\\min}}={c}$\nN={len(ms)} '
                     f'({100*frac:.0f}%)', fontsize=9)
        ax.set_xlabel(r'$\log_{10}M_{200c}$' if j == 0 else '')
        ax.text(0.04, 0.95, f'skew={sk:+.2f}\nkurt={ku:+.2f}\n'
                f'SW p={sw_p:.1e}', transform=ax.transAxes, va='top',
                fontsize=8)
        # bottom: Q-Q vs normal
        ax2 = axes[1, j]
        stats.probplot(ms, dist='norm', plot=ax2)
        ax2.set_title('')
        ax2.get_lines()[0].set_markersize(2)
        ax2.get_lines()[0].set_alpha(0.4)
        ax2.set_xlabel('normal quantiles' if j == 0 else '')
        ax2.set_ylabel(r'$\log_{10}M_{200c}$' if j == 0 else '')

    fig.suptitle('Phase A: Gaussianity of the richness-selected mass population '
                 r'$\varphi_{\rm sel}(m)$  (dC100)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(OUT, 'phaseA_gaussianity.png')
    fig.savefig(p, dpi=130)
    print(f'\nsaved {p}\n')

    print(f'{"lam_min":>8} {"N":>6} {"frac":>6} {"mean":>7} {"std":>6} '
          f'{"skew":>7} {"kurt":>7} {"SW_p":>9}')
    for c, n, fr, mu_, sd_, sk, ku, swp in rows:
        print(f'{c:>8} {n:>6} {fr:>6.2f} {mu_:>7.3f} {sd_:>6.3f} '
              f'{sk:>+7.3f} {ku:>+7.3f} {swp:>9.1e}')


if __name__ == '__main__':
    main()
