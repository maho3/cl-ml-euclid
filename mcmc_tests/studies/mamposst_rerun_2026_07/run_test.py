"""One-off calibration test on the FIXED MAMPOSSt fits (normal-prior redo).

Collaborator note: the previous MAMPOSSt fits accidentally assumed a LOGNORMAL
mass prior instead of a NORMAL one; these are the corrected fits.
File: saved_models/mamposst_fixed_jul0126/MAM_Deep100_summary.dat
  cols: #ClusterID  lMassMam  lmlow(68)  lmup(68)  z  richness
  lMassMam is already log10 M200c (no r200 conversion). 68% interval ~symmetric,
  so we summarise each cluster as Gaussian: mu = lMassMam, sigma = half-width.

Runs the adopted bivariate forward calibration (linear map, heteroscedastic
width, rho fixed at the cal-subset value), NO lambda_phot cut, vs the true-mass
reference on the same clusters. Reports the 3D tension d. Same split as the
COLLAB finals (dC100, cal_frac=0.1, seed=3) so it is directly comparable to the
OLD mamp result (d~7.4).
"""
import os
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from mcmc_tests.data import DATADIR, HEADER, M0_PIV, Z0
from mcmc_tests.synth import SynthData
from mcmc_tests.fit import run_candidate, run_reference
from mcmc_tests.two_stage import stage1_calibrate
from mcmc_tests.likelihoods.bivariate import BivariateForwardCal
from mcmc_tests.compare import tension, corner_overlay
from mcmc_tests.collab_plots import scaling_plot

HERE = os.path.dirname(__file__)
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

MAM = ('/Users/maho/git/cl-ml-euclid/saved_models/mamposst_fixed_jul0126/'
       'MAM_Deep100_summary.dat')
CAL_FRAC = 0.1
SEED = 3
SET = dict(num_warmup=500, num_samples=1500, num_chains=4)   # full-ish, one-off
KEYS = ['pi0', 'Fm', 'Gz']


def load():
    # --- new MAMPOSSt summary (already log-mass) ---
    m = pd.read_csv(MAM, sep=r'\s+', comment='#',
                    names=['id', 'lmam', 'lmlo', 'lmup', 'z', 'rich'])
    m['id'] = m['id'].astype(int)
    m['mu'] = m['lmam']
    m['sig'] = (m['lmup'] - m['lmlo']) / 2.0

    # --- processed dC100 truth / richness / z / Ngal, joined by cluster id ---
    dp = os.path.join(DATADIR, f'{HEADER}dC100')
    ids = np.load(os.path.join(dp, 'ids_batch.npy'))
    mtrue = np.load(os.path.join(dp, 'theta_batch.npy'))[:, 0]
    metas = np.load(os.path.join(dp, 'metas_batch.npy'))
    rich = metas[:, 1]           # lambda_phot (AMICO)
    zphot = metas[:, 3]          # z_phot (same channel as data.py)
    ngal = np.load(os.path.join(dp, 'x_sum.npy'))[:, -1]
    proc = pd.DataFrame(dict(id=ids.astype(int), mtrue=mtrue, rich=rich,
                             z=zphot, ngal=ngal))

    df = m[['id', 'mu', 'sig']].merge(proc, on='id', how='inner')

    # --- QC (mirror data.py): mu in (12,16), sig<1, Ngal>=3, finite ---
    ok = ((df['mu'] > 12) & (df['mu'] < 16) & (df['sig'] < 1)
          & (df['ngal'] >= 3) & np.isfinite(df['mu']) & np.isfinite(df['sig'])
          & np.isfinite(df['mtrue']))
    df = df[ok].reset_index(drop=True)
    return df


def build(df):
    mu = df['mu'].values
    sig = df['sig'].values
    mtrue = df['mtrue'].values
    z = df['z'].values
    zeta = np.log10((1 + z) / (1 + Z0))
    ell = np.log10(df['rich'].values)
    # phi(m|z): parent Gaussian population, fit on the full sample
    reg = LinearRegression().fit(zeta[:, None], mtrue)
    mpi = reg.predict(zeta[:, None])
    sig_pi = float(np.std(mtrue - mpi))
    # deterministic cal/main split (same recipe as data.py)
    rng = np.random.default_rng(SEED)
    is_cal = rng.random(len(mu)) < CAL_FRAC
    D = SynthData(mu, sig, mtrue, zeta, ell, mpi, sig_pi, is_cal,
                  model='mamp_fixed', dataset='dC100')
    return D


def main():
    df = load()
    D = build(df)
    print(f'loaded {len(df)} QC clusters  (cal={int(D.is_cal.sum())}, '
          f'main={int(D.sel.sum())})  sig_pi={D.sig_pi:.3f}  '
          f'mean_sig={df["sig"].mean():.3f}')

    fixed = stage1_calibrate(D)
    print(f'stage1: a={fixed["a"]:.3f} b={fixed["b"]:.3f} '
          f'omega={fixed["omega"]:.3f} sigl={fixed["sigl"]:.3f} '
          f'rho={fixed["rho"]:.3f} (N_cal={fixed["N_cal"]})')

    lik = BivariateForwardCal(map='linear', width='hetero',
                              rho_prior=float(fixed['rho']), lambda_min=None)
    cand, _ = run_candidate(D, lik, M0_PIV, M0_PIV, settings=SET, seed=SEED,
                            max_tree_depth=7)
    ref, _ = run_reference(D, M0_PIV, settings=SET, seed=SEED + 1)
    t = tension(cand, ref)

    corner_overlay(cand, ref, os.path.join(PLOTS, 'corner.png'),
                   title=f'MAMPOSSt fixed (normal prior), no cut  (d={t["d"]:.2f})')
    scaling_plot(D, cand, ref, os.path.join(PLOTS, 'scaling.png'),
                 kind='forward', title='MAMPOSSt fixed', step=3)

    rec = dict(N=len(df), N_main=int(D.sel.sum()), N_cal=int(D.is_cal.sum()),
               d=t['d'], PASS=t['PASS'], rho_cal=fixed['rho'],
               cand={k: dict(med=float(np.median(cand[k])),
                             sd=float(np.std(cand[k]))) for k in KEYS},
               ref={k: dict(med=float(np.median(ref[k])),
                            sd=float(np.std(ref[k]))) for k in KEYS})
    json.dump(rec, open(os.path.join(HERE, 'result.json'), 'w'), indent=2)
    print(f'\n  d = {t["d"]:.2f}   ({"PASS" if t["PASS"] else "FAIL"})')
    for k in KEYS:
        print(f'  {k:4s}  cand={rec["cand"][k]["med"]:.3f}'
              f"±{rec['cand'][k]['sd']:.3f}   ref={rec['ref'][k]['med']:.3f}"
              f"±{rec['ref'][k]['sd']:.3f}")


if __name__ == '__main__':
    main()
