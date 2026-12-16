"""Phase B gates for the truncated (lambda_min) bivariate likelihood.

Three checks, all deterministic (no MCMC):

  (1) NO-OP: with lambda_min far below all richness the survival term ln S -> 0,
      so the truncated log-density equals the untruncated one to ~1e-10.

  (2) INJECT-RECOVER UNDER SELECTION: generate clusters from a KNOWN forward
      bivariate model, apply a real cut (ell >= L), and profile the main-sample
      log-density over (pi0, Fm) holding nuisances at truth. The truncation-ON
      surface must peak at the injected truth; truncation-OFF (same cut data, no
      survival term) must peak at a BIASED, steeper Fm -- selection mimics a
      steeper relation, and the survival term is what removes it.

  (3) SPEED: ms/eval of the jax model log-density with vs without the survival
      term on the full dC100 gnn_npe main sample.

Mirrors the numpy of mcmc_tests/likelihoods/bivariate.py main term exactly.
"""
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp as _lse, log_ndtr as _log_ndtr

from mcmc_tests.data import Data, M0_PIV
from mcmc_tests.likelihoods.bivariate import BivariateForwardCal
from mcmc_tests.fit import prepare

M0 = M0_PIV
MREF = M0_PIV


def _ln(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


def gen_synth(N=4000, pi0=1.40, Fm=1.05, Gz=0.0, a=13.78, b=0.75,
              omega=0.16, sigl=0.30, rho=0.45, seed=1):
    """Draw m ~ N(m0,sig0); (mu,ell) jointly given m with correlation rho."""
    rng = np.random.default_rng(seed)
    sig0 = 0.348
    m = rng.normal(M0, sig0, N)
    zeta = np.zeros(N)
    cov = np.array([[omega ** 2, rho * omega * sigl],
                    [rho * omega * sigl, sigl ** 2]])
    eta = rng.multivariate_normal([0, 0], cov, N)
    mu = a + b * (m - MREF) + eta[:, 0]
    ell = pi0 + Fm * (m - M0) + Gz * zeta + eta[:, 1]
    sigma = rng.uniform(0.15, 0.22, N)        # reported widths (const-ish)
    truth = dict(pi0=pi0, Fm=Fm, Gz=Gz, a=a, b=b, omega=omega, sigl=sigl, rho=rho)
    return m, zeta, mu, ell, sigma, truth


def main_logdens(mu, ell, zeta, mpi, sig_pi, grid, P, L=None):
    """numpy copy of bivariate main term sum, given param dict P. L = log10 cut."""
    mg = grid[None, :]
    cal_g = P['a'] + P['b'] * (mg - MREF)
    om = P['omega']
    beta = P['rho'] * P['sigl'] / om
    sd = P['sigl'] * np.sqrt(1 - P['rho'] ** 2)
    ln_pi = _ln(mg, mpi[:, None], sig_pi)
    ln_c = _ln(mu[:, None], cal_g, om)
    cond_mean = (P['pi0'] + P['Fm'] * (mg - M0) + P['Gz'] * zeta[:, None]
                 + beta * (mu[:, None] - cal_g))
    ln_r = _ln(ell[:, None], cond_mean, sd)
    ln_S = 0.0 if L is None else _log_ndtr((cond_mean - L) / sd)
    num = _lse(ln_pi + ln_c + ln_r, axis=1)
    den = _lse(ln_pi + ln_c + ln_S, axis=1)
    return float(np.sum(num - den))


def profile(mu, ell, zeta, mpi, sig_pi, grid, truth, L, use_S):
    """Profile main log-density over (pi0, Fm) at fixed nuisances; return argmax."""
    P0 = dict(truth)
    pis = np.linspace(truth['pi0'] - 0.20, truth['pi0'] + 0.20, 41)
    fms = np.linspace(truth['Fm'] - 0.40, truth['Fm'] + 0.40, 81)
    best, arg = -np.inf, None
    for pi0 in pis:
        for Fm in fms:
            P = dict(P0, pi0=pi0, Fm=Fm)
            v = main_logdens(mu, ell, zeta, mpi, sig_pi, grid, P,
                             L=(L if use_S else None))
            if v > best:
                best, arg = v, (pi0, Fm)
    return arg


def check_noop():
    print('--- (1) no-op: lambda_min below all richness ---')
    D = Data('gnn_npe', 'dC100', cal_frac=0.1, seed=3)
    grid = D.mass_grid()
    main = D.main()
    mu = np.asarray(main['mu']); ell = np.asarray(main['ell'])
    zeta = np.asarray(main['zeta']); mpi = np.asarray(main['mpi'])
    P = dict(pi0=1.4, Fm=1.0, Gz=0.0, a=13.78, b=0.75, omega=0.16,
             sigl=0.30, rho=0.45)
    a0 = main_logdens(mu, ell, zeta, mpi, main['sig_pi'], grid, P, L=None)
    a1 = main_logdens(mu, ell, zeta, mpi, main['sig_pi'], grid, P,
                      L=np.log10(1e-3))   # L=-3, far below any richness
    print(f'  logdens  none={a0:.6f}  L=-3={a1:.6f}  |diff|={abs(a0-a1):.2e}')
    assert abs(a0 - a1) < 1e-6, 'survival term not a no-op below the richness floor'
    print('  PASS\n')


def check_recover(lambda_min=20.0):
    print(f'--- (2) inject-recover under selection (lambda_min={lambda_min}) ---')
    m, zeta, mu, ell, sigma, truth = gen_synth()
    L = np.log10(lambda_min)
    keep = ell >= L
    frac = keep.mean()
    m, zeta, mu, ell, sigma = (a[keep] for a in (m, zeta, mu, ell, sigma))
    # phi(m|z): parent population (use the FULL injected mean/std -> Gaussian)
    mpi = np.full(len(m), M0)         # zeta=0, so phi mean is m0
    sig_pi = 0.348
    grid = np.linspace(11.5, 16.0, 301)
    on = profile(mu, ell, zeta, mpi, sig_pi, grid, truth, L, use_S=True)
    off = profile(mu, ell, zeta, mpi, sig_pi, grid, truth, L, use_S=False)
    print(f'  retained {keep.sum()} ({100*frac:.0f}%)  truth: '
          f"pi0={truth['pi0']:.3f} Fm={truth['Fm']:.3f}")
    print(f'  trunc ON : pi0={on[0]:.3f}  Fm={on[1]:.3f}   '
          f"(dFm={on[1]-truth['Fm']:+.3f})")
    print(f'  trunc OFF: pi0={off[0]:.3f}  Fm={off[1]:.3f}   '
          f"(dFm={off[1]-truth['Fm']:+.3f})")
    ok = (abs(on[1] - truth['Fm']) < 0.06
          and abs(off[1] - truth['Fm']) > abs(on[1] - truth['Fm']) + 0.02)
    print('  PASS\n' if ok else '  *** CHECK: ON should recover, OFF biased ***\n')
    return on, off, truth


def check_speed():
    print('--- (3) speed: jax log-density with vs without survival ---')
    from numpyro.infer.util import log_density
    D = Data('gnn_npe', 'dC100', cal_frac=0.1, seed=3)
    fixed = dict(pi0=1.4, Fm=1.0, Gz=0.0, a=13.78, b_fwd=0.75, omega=0.16,
                 sigl=0.30, rho=0.45, c0=1.4, c1=1.0, c2=0.0)
    for tag, lm in [('no-cut', None), ('lambda_min=20', 20.0)]:
        lik = BivariateForwardCal(map='linear', width='const',
                                  rho_prior=0.45, lambda_min=lm)
        prepped = prepare(D, lik, MREF)

        def f(params):
            return log_density(lambda: lik.numpyro_model(prepped, M0, MREF),
                               (), {}, params)[0]
        jf = jax.jit(f)
        jf(fixed).block_until_ready()
        t = time.time()
        for _ in range(200):
            jf(fixed).block_until_ready()
        ms = (time.time() - t) / 200 * 1e3
        g = jax.jit(jax.grad(f))
        g(fixed)['Fm'].block_until_ready()
        t = time.time()
        for _ in range(200):
            g(fixed)['Fm'].block_until_ready()
        gms = (time.time() - t) / 200 * 1e3
        print(f'  {tag:14s}  {ms:6.3f} ms/eval   {gms:6.3f} ms/grad')
    print()


if __name__ == '__main__':
    check_noop()
    check_recover(20.0)
    check_speed()
