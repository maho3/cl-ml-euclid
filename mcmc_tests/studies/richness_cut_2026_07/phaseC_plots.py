"""Phase C headline diagnostics from studies/richness_cut_2026_07/results.json.

Two products:
  - phaseC_summary.png: 2x2 panels vs lambda_min for mamp and gnn_npe --
      (a) 3D tension d (candidate vs cut-matched reference);
      (b) F_lambda: candidate (points) vs reference (band);
      (c) pi0: candidate vs reference;
      (d) sigma(F_lambda) (constraint width) + retained N_main (twin axis).
  - a printed markdown table for RESULTS-style logging.
"""
import os
import json

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
PLOTS = os.path.join(HERE, 'plots')
COL = {'gnn_npe': 'C0', 'mamp': 'C3'}


def load():
    recs = json.load(open(os.path.join(HERE, 'results.json')))
    by = {}
    for r in recs:
        if 'error' in r:
            continue
        by.setdefault(r['model'], []).append(r)
    for m in by:
        by[m].sort(key=lambda r: r['lambda_min'])
    return by


def main():
    by = load()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    for model, recs in by.items():
        c = COL[model]
        lam = [r['lambda_min'] for r in recs]
        d = [r['d'] for r in recs]
        fm = [r['cand']['Fm']['med'] for r in recs]
        fm_sd = [r['cand']['Fm']['sd'] for r in recs]
        fm_ref = [r['ref']['Fm']['med'] for r in recs]
        fm_ref_sd = [r['ref']['Fm']['sd'] for r in recs]
        pi = [r['cand']['pi0']['med'] for r in recs]
        pi_sd = [r['cand']['pi0']['sd'] for r in recs]
        pi_ref = [r['ref']['pi0']['med'] for r in recs]
        n = [r['N_main'] for r in recs]

        # (a) tension d
        ax[0, 0].plot(lam, d, 'o-', color=c, label=model)
        # (b) F_lambda candidate vs reference band
        ax[0, 1].errorbar(lam, fm, yerr=fm_sd, fmt='o-', color=c, label=model,
                          capsize=3)
        ax[0, 1].fill_between(lam, np.array(fm_ref) - np.array(fm_ref_sd),
                              np.array(fm_ref) + np.array(fm_ref_sd),
                              color=c, alpha=0.15)
        ax[0, 1].plot(lam, fm_ref, '--', color=c, alpha=0.6)
        # (c) pi0 candidate vs reference
        ax[1, 0].errorbar(lam, pi, yerr=pi_sd, fmt='o-', color=c, label=model,
                          capsize=3)
        ax[1, 0].plot(lam, pi_ref, '--', color=c, alpha=0.6)
        # (d) sigma(F_lambda) precision + N
        ax[1, 1].plot(lam, fm_sd, 's-', color=c, label=f'{model} $\\sigma(F)$')

    ax[0, 0].axhline(1.0, color='k', ls=':', lw=1)
    ax[0, 0].set(xlabel=r'$\lambda_{\min}$', ylabel=r'tension $d$',
                 title='(a) candidate vs cut-matched reference')
    ax[0, 0].legend()
    ax[0, 1].set(xlabel=r'$\lambda_{\min}$', ylabel=r'$F_\lambda$',
                 title='(b) slope: points=candidate, band/dashed=reference')
    ax[0, 1].legend()
    ax[1, 0].set(xlabel=r'$\lambda_{\min}$', ylabel=r'$\pi_0$',
                 title='(c) amplitude: points=candidate, dashed=reference')
    ax[1, 0].legend()
    ax[1, 1].set(xlabel=r'$\lambda_{\min}$', ylabel=r'$\sigma(F_\lambda)$',
                 title='(d) constraint width (precision cost of the cut)')
    ax[1, 1].legend()
    fig.suptitle('Phase C: minimum-richness cut, mamp vs gnn_npe (dC100)',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(PLOTS, 'phaseC_summary.png')
    fig.savefig(p, dpi=130)
    print('saved', p, '\n')

    # markdown table
    print('| model | lam_min | N_main | rho | d | Fm cand | Fm ref | '
          'pi0 cand | pi0 ref |')
    print('|---|---|---|---|---|---|---|---|---|')
    for model, recs in by.items():
        for r in recs:
            print(f"| {model} | {r['lambda_min']} | {r['N_main']} | "
                  f"{r['rho_cal']:.2f} | {r['d']:.2f} | "
                  f"{r['cand']['Fm']['med']:.3f}±{r['cand']['Fm']['sd']:.3f} | "
                  f"{r['ref']['Fm']['med']:.3f} | "
                  f"{r['cand']['pi0']['med']:.3f}±{r['cand']['pi0']['sd']:.3f} | "
                  f"{r['ref']['pi0']['med']:.3f} |")


if __name__ == '__main__':
    main()
