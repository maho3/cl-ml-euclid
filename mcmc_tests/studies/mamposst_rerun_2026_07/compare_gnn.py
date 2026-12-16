"""Estimator-level diagnostics: fixed MAMPOSSt vs gnn_npe (dC100).

Compares the two mass estimators directly against the true masses (NO MCMC / no
likelihood), on their own QC'd samples. Produces the metrics table and the
z-dependence figure used in the collaborator note. gnn_npe is the 'good' baseline.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from mcmc_tests.data import Data, M0_PIV, Z0
from mcmc_tests.studies.mamposst_rerun_2026_07.run_test import load, build

HERE = os.path.dirname(__file__)
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)


def channel(mu, mtrue, z, sigma):
    """Return the estimator-vs-truth diagnostic metrics."""
    zeta = np.log10((1 + z) / (1 + Z0))
    dm = mtrue - M0_PIV
    b = np.polyfit(dm, mu, 1)[0]
    c2 = np.polyfit(dm, mu, 2)[0]
    res_lin = mu - np.polyval(np.polyfit(dm, mu, 1), dm)
    zslope = np.polyfit(zeta, res_lin, 1)[0]
    # partial z-slope controlling for curvature (mu ~ 1, dm, dm^2, zeta)
    X = np.vstack([np.ones_like(dm), dm, dm ** 2, zeta]).T
    gz = np.linalg.lstsq(X, mu, rcond=None)[0][3]
    pull = (mu - mtrue) / sigma
    return dict(N=len(mu), bias=float(np.mean(mu - mtrue)),
                corr=float(np.corrcoef(mu, mtrue)[0, 1]), b=float(b),
                c2=float(c2), zslope=float(zslope), gz=float(gz),
                pull_mean=float(pull.mean()), pull_std=float(pull.std()),
                scatter=float(np.std(mu - mtrue)), sig_med=float(np.median(sigma)))


def binned(x, y, nb=10):
    e = np.quantile(x, np.linspace(0, 1, nb + 1))
    c = 0.5 * (e[:-1] + e[1:])
    m = np.array([np.median(y[(x >= e[i]) & (x < e[i + 1])]) for i in range(nb)])
    s = np.array([y[(x >= e[i]) & (x < e[i + 1])].std() for i in range(nb)])
    return c, m, s


def main():
    # --- fixed MAMPOSSt ---
    D = build(load())
    mam = dict(mu=D.mu, mtrue=D.mtrue, z=D.z, sigma=D.sigma)
    # --- gnn_npe (good baseline) ---
    G = Data('gnn_npe', 'dC100')
    gnn = dict(mu=G.mu, mtrue=G.mtrue, z=G.z, sigma=G.sigma)

    mm = channel(**mam)
    gg = channel(**gnn)

    # ---- metrics table ----
    keys = [('N', 'N', '{:d}'), ('bias', 'mean(mu - m_true) [dex]', '{:+.3f}'),
            ('corr', 'corr(mu, m_true)', '{:.3f}'),
            ('b', 'slope d mu / d m_true', '{:.3f}'),
            ('c2', 'curvature (quad coef)', '{:+.3f}'),
            ('zslope', 'z-drift: d resid / d zeta', '{:+.3f}'),
            ('gz', '  same, curvature-controlled', '{:+.3f}'),
            ('pull_mean', 'pull mean (mu-m_true)/sigma', '{:+.2f}'),
            ('pull_std', 'pull std', '{:.2f}'),
            ('scatter', 'std(mu - m_true) [dex]', '{:.3f}'),
            ('sig_med', 'median reported sigma [dex]', '{:.3f}')]
    print(f'{"metric":32s} {"MAMPOSSt":>12s} {"gnn_npe":>12s}')
    for k, lab, fmt in keys:
        print(f'{lab:32s} {fmt.format(mm[k]):>12s} {fmt.format(gg[k]):>12s}')

    # ---- figure: 3 panels, mamp (red) vs gnn (blue) ----
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    for d, met, col, lab in [(mam, mm, 'C3', 'MAMPOSSt (fixed)'),
                             (gnn, gg, 'C0', 'gnn_npe')]:
        mu, mt, z, sig = d['mu'], d['mtrue'], d['z'], d['sigma']
        # (a) mu vs m_true
        ax[0].plot(mt, mu, '.', color=col, ms=2, alpha=0.15)
        c, m, _ = binned(mt, mu)
        ax[0].plot(c, m, '-o', color=col, ms=4, lw=1.8, label=lab)
        # (b) z-drift: residual AFTER removing each estimator's mass trend, so
        # this isolates redshift dependence at fixed mass (not the mass-z
        # correlation acting through regression-to-mean). Matches the zslope metric.
        res = mu - np.polyval(np.polyfit(mt - M0_PIV, mu, 1), mt - M0_PIV)
        cz, mz, sz = binned(z, res)
        ax[1].plot(cz, mz, '-o', color=col, ms=4, lw=1.8,
                   label=f'{lab}  (slope {met["zslope"]:+.2f})')
        ax[1].fill_between(cz, mz - sz, mz + sz, color=col, alpha=0.12)
        # (c) pull
        pull = (mu - mt) / sig
        ax[2].hist(pull, bins=60, range=(-6, 6), density=True, color=col,
                   alpha=0.45, label=lab)

    lim = [12.6, 15.2]
    ax[0].plot(lim, lim, 'k:', lw=1, label='1:1 (unbiased)')
    ax[0].set(xlim=lim, ylim=lim, xlabel=r'true $\log_{10}M_{200c}$',
              ylabel=r'estimated $\log_{10}M_{200c}$',
              title='(a) estimate vs truth')
    ax[0].legend(fontsize=8, loc='upper left')

    ax[1].axhline(0, color='k', lw=1, ls=':')
    ax[1].set(xlabel='redshift $z$',
              ylabel=r'mass-detrended residual [dex]',
              title='(b) z-dependence of the mass bias (at fixed mass)')
    ax[1].legend(fontsize=8)

    xs = np.linspace(-6, 6, 200)
    ax[2].plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), 'k-', lw=1.2,
               label=r'$\mathcal{N}(0,1)$ (well-calibrated)')
    ax[2].set(xlabel=r'pull $(\mu - m_{\rm true})/\sigma$', ylabel='density',
              title='(c) bias & error-bar calibration', xlim=(-6, 6))
    ax[2].legend(fontsize=8)

    fig.suptitle('MAMPOSSt (fixed) vs gnn_npe mass estimates — dC100', y=1.02)
    fig.tight_layout()
    p = os.path.join(PLOTS, 'mamp_vs_gnn.png')
    fig.savefig(p, dpi=130, bbox_inches='tight')
    print(f'\nsaved {p}')


if __name__ == '__main__':
    main()
