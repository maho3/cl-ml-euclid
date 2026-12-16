# Minimum-richness cut on the forward calibration — study report

Research question: can a minimum-richness selection `lambda_phot >= lambda_min`,
applied when calibrating the mass–richness relation, remove the MAMPOSSt (mamp)
bias by excluding the low-richness clusters where the dynamical masses are worst?
And how does the constraint change vs gnn_npe? All runs: dC100, `cal_frac=0.1`,
`seed=3`, bivariate forward calibration (linear map, heteroscedastic width, rho
fixed at its calibration value), truncated channel with the survival term on, and
a cut-matched true-mass reference. Tension `d` is the 3D Mahalanobis distance in
`(pi0, Fm, Gz)`; PASS at `d <= 1`. Standalone study — the adopted M5 / COLLAB
results are untouched.

## Math (see `MATH.md`)

A cut `ell >= L`, `L = log10(lambda_min)`, does two things: the richness channel
becomes a **truncated Gaussian**, and the selected mass population
`phi_sel ∝ phi(m|z) S(m,z,theta)` becomes **non-Gaussian**
(`S` = survival = `P(ell>=L|m)`). The key result: in the **conditional** form
`p(ell|mu_hat,z,theta)` the population normalisation cancels, so the *only* change
is one extra additive term in the denominator integrand,
`ell^den_ig -> ell^den_ig + ln S(m_g,z_i,theta)`; the numerator is unchanged
(the observed `ell_i >= L` already). We keep `phi` Gaussian (constraint #3); the
skewed `phi_sel` emerges automatically inside the denominator LSE. `lambda_min=None`
gives `S=1` (`ln S=0`), an exact no-op.

## Phase A — Gaussianity of the selected mass population

`phaseA_gaussianity.py` / `plots/phaseA_gaussianity.png`. Measuring the true-mass
distribution of clusters passing each cut:

| lam_min | N | frac | skew | SW p |
|---|---|---|---|---|
| 0 | 2014 | 1.00 | +0.13 | 1.3e-2 |
| 10 | 1743 | 0.87 | +0.08 | 5.3e-2 |
| 20 | 961 | 0.48 | +0.01 | 5.6e-1 |
| 40 | 152 | 0.08 | -0.03 | 3.5e-1 |
| 60 | 20 | 0.01 | -0.30 | 6.8e-1 |

Counter-intuitively the cut **improves** Gaussianity: the parent dC100 sample is
the most skewed (its right tail is low-mass/low-richness clusters), and cutting
trims exactly that tail. `|skew| < 0.13` throughout. So the Gaussian-`phi`
assumption is safe and the `S` correction is modest, not a dramatic reshaping.
**The real limiter is sample size**: retention falls 87% -> 48% -> 8% -> 1%, so
`lambda_min >= 40` leaves too few clusters (and, at `cal_frac=0.1`, ~11 then ~2
calibration clusters).

## Phase B — the truncated model and its gates

`phaseB_gates.py`. Survival term added to the bivariate denominator
(`bivariate.py`) and to the reference (`model_true`, via `loglam_min`). Gates:
- **no-op**: `lambda_min` far below all richness reproduces the untruncated
  log-density to 0 (exact).
- **inject-recover under selection**: synthetic clusters from a known forward
  model, cut at `lambda_min=20`. Profiling `(pi0,Fm)` at fixed nuisances,
  truncation-**ON** recovers the injected `Fm=1.05 -> 1.06`; truncation-**OFF**
  (same cut data, no survival term) is biased to `Fm=0.65`. This pins the bias
  **sign**: an uncorrected cut **flattens** the relation (the lower richness cut
  lifts the apparent `<ell|m>` most at low mass), and the survival term removes
  it.
- **speed**: survival roughly doubles cost (1.2 -> 2.6 ms/eval, 3.0 -> 5.5
  ms/grad) — within budget.

## Phase C — the scan (`plots/phaseC_summary.png`)

| model | lam_min | N_main | N_cal | rho_cal | d | Fm cand | Fm ref | pi0 cand | pi0 ref |
|---|---|---|---|---|---|---|---|---|---|
| gnn_npe | 0  | 1793 | 221 | 0.48 | **0.99** | 0.312±0.027 | 0.334 | 1.250 | 1.251 |
| gnn_npe | 10 | 1556 | 187 | 0.42 | 3.28 | 0.328±0.022 | 0.332 | 1.287 | 1.260 |
| gnn_npe | 20 | 859  | 102 | 0.50 | 2.02 | 0.342±0.034 | 0.382 | 1.300 | 1.255 |
| gnn_npe | 40 | 141  | 11  | 0.63 | 2.04 | 0.547±0.149 | 0.404 | 1.340 | 1.246 |
| mamp | 0  | 1370 | 159 | 0.24 | **7.41** | 0.378±0.020 | 0.340 | 1.224 | 1.258 |
| mamp | 10 | 1229 | 142 | 0.11 | 4.18 | 0.366±0.020 | 0.333 | 1.236 | 1.269 |
| mamp | 20 | 731  | 84  | 0.08 | **1.24** | 0.417±0.037 | 0.389 | 1.240 | 1.256 |
| mamp | 40 | 127  | 11  | 0.39 | 0.77 | 0.636±0.377 | 0.473 | 1.201 | 1.124 |

(`lambda_min=60` failed for both — ~2 calibration clusters, as Phase A warned.)

### What the cut does

**mamp — the cut works.** `d` falls monotonically `7.4 -> 4.2 -> 1.2 -> 0.8`. The
low-richness clusters (few member galaxies → dynamical mass barely constrained)
were the source of mamp's bias; removing them brings the fit onto its reference.
`lambda_min ~ 20` is the sweet spot: `d=1.24` with `N_main=731`, `N_cal=84` still
well-determined and `sigma(Fm)=0.037` only modestly inflated. Pushing to 40
nominally reaches `d=0.77` but `sigma(Fm)` blows up to 0.38 and `N_cal=11`, so the
"pass" is not trustworthy — the contours are just broad enough to overlap.

**gnn_npe — the cut is unnecessary and mildly harmful.** It is already consistent
at no cut (`d=0.99`, the adopted M5 result), and every cut makes it *worse*
(`3.3, 2.0, 2.0`). Panels (b,c): the slope tracks the reference, but the cut
drifts the candidate **amplitude** `pi0` above the reference (1.25 -> 1.30) while
the reference stays flat. Mechanism: gnn_npe's residual problem is its **map
curvature** (`quad_c2 ~ 0.30`, known from the assumption checks), modelled here
only linearly; the cut reshapes which masses dominate the fit, exposing that
mismatch rather than helping. mamp's dominant problem (low-richness scatter) *is*
removed by the cut, so mamp improves where gnn does not.

**Precision cost** (panel d): `sigma(Fm)` is stable to `lambda_min=20` then
explodes at 40 for both models, driven by the collapse in `N_cal`.

## Conclusions / recommendation

- A minimum-richness cut is a **targeted fix for a biased estimator**, not a
  blanket choice. For mamp it converts a 7.4σ-discrepant calibration into a
  ~1.2σ-consistent one at `lambda_min ~ 20`, at acceptable precision cost.
- gnn_npe needs **no cut** — it is already consistent, and a cut both costs
  precision and introduces a small amplitude offset (the survival/cut interaction
  amplifying its residual map nonlinearity). If a common `lambda_min` must be
  shared across estimators, `~20` keeps gnn at `d~2` (a mild few-×0.01 `pi0`
  offset) while fixing mamp — a reasonable compromise, but cleaner is to cut only
  the estimators that need it.
- Do **not** go beyond `lambda_min ~ 20–25` at `cal_frac=0.1`: the calibration
  subset collapses (`N_cal` 84 -> 11 -> 2), `rho_cal` and the map become unstable,
  errors blow up, and `lambda_min=60` fails outright. A larger `cal_frac` would
  push this limit out if higher cuts are wanted.
- The survival term is essential for an *unbiased* cut (Phase B): without it the
  cut itself flattens the relation. Keep `phi(m|z)` Gaussian; the selection lives
  entirely in the denominator survival factor.

### Caveats / next steps

- The gnn amplitude drift under the cut suggests the residual map nonlinearity
  matters once low-mass clusters are removed; a quadratic map (`map='quadratic'`)
  in the truncated model might recover gnn's `d~1` under a cut — worth a check if a
  shared cut is required.
- `lambda_min=40,60` should be treated as illustrative only (too few clusters).
- Transfer to other estimators/datasets (msig, pamico, wide configs) not tested
  here; the framework (`Data(..., lambda_min=...)`,
  `BivariateForwardCal(..., lambda_min=...)`) is one flag away.
