"""Phase C: scan the minimum-richness cut lambda_min for mamp and gnn_npe.

For each (model, lambda_min): fit the truncated bivariate forward calibration
(width='hetero', rho fixed at its calibration-subset value, survival term on) and
its CUT-MATCHED true-mass reference, then record the 3D tension d, the parameter
medians/errors, and the retained sample sizes. cut=0 -> lambda_min=None (no cut),
the baseline already adopted in the COLLAB report.

Writes studies/richness_cut_2026_07/results.json (the ledger) + per-fit corner overlays.
Run: python -m mcmc_tests.studies.richness_cut_2026_07.phaseC_scan
"""
import os
import json

import numpy as np

from mcmc_tests.data import Data, M0_PIV
from mcmc_tests.fit import run_candidate, run_reference
from mcmc_tests.two_stage import stage1_calibrate
from mcmc_tests.likelihoods.bivariate import BivariateForwardCal
from mcmc_tests.compare import tension, corner_overlay

HERE = os.path.dirname(__file__)
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

MODELS = ['gnn_npe', 'mamp']
CUTS = [0, 10, 20, 40, 60]
SET = dict(num_warmup=400, num_samples=800, num_chains=2)
CAL_FRAC = 0.1
SEED = 3
KEYS = ['pi0', 'Fm', 'Gz']


def summarize(samp):
    return {k: dict(med=float(np.median(samp[k])), sd=float(np.std(samp[k])))
            for k in KEYS}


def run_one(model, cut):
    lam = None if cut == 0 else float(cut)
    D = Data(model, 'dC100', cal_frac=CAL_FRAC, seed=SEED, lambda_min=lam)
    n_main, n_cal = int(D.sel.sum()), int(D.is_cal.sum())
    fixed = stage1_calibrate(D)
    lik = BivariateForwardCal(map='linear', width='hetero',
                              rho_prior=float(fixed['rho']), lambda_min=lam)
    cand, _ = run_candidate(D, lik, M0_PIV, M0_PIV, settings=SET, seed=SEED,
                            max_tree_depth=7)
    ref, _ = run_reference(D, M0_PIV, settings=SET, seed=SEED + 1)
    t = tension(cand, ref)
    tag = f'{model}_lam{cut}'
    corner_overlay(cand, ref, os.path.join(PLOTS, f'{tag}_corner.png'),
                   title=f'{model}  lambda_min={cut}  (d={t["d"]:.2f}, '
                         f'N={n_main})')
    rec = dict(model=model, lambda_min=cut, d=t['d'], PASS=t['PASS'],
               rho_cal=fixed['rho'], N_main=n_main, N_cal=n_cal,
               cand=summarize(cand), ref=summarize(ref))
    print(f'[{tag}] d={t["d"]:.2f}  N_main={n_main} N_cal={n_cal}  '
          f'rho={fixed["rho"]:.2f}  '
          f'Fm={rec["cand"]["Fm"]["med"]:.3f}/{rec["ref"]["Fm"]["med"]:.3f}  '
          f'pi0={rec["cand"]["pi0"]["med"]:.3f}/{rec["ref"]["pi0"]["med"]:.3f}')
    return rec


def main():
    out = []
    for model in MODELS:
        for cut in CUTS:
            try:
                out.append(run_one(model, cut))
            except Exception as e:
                print(f'[{model}_lam{cut}] FAILED: {e}')
                out.append(dict(model=model, lambda_min=cut, error=str(e)))
            json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'),
                      indent=2, default=float)
    print('\nwrote', os.path.join(HERE, 'results.json'))


if __name__ == '__main__':
    main()
