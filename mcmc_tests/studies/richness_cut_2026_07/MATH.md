# Math of a minimum-richness cut on the forward calibration

Research note — how imposing a selection $\lambda_{\rm phot}\ge\lambda_{\min}$ on the
clusters used to calibrate the mass–richness relation changes the forward
likelihood. Goal: clean up the low-richness MAMPOSSt (mamp) bias by excluding the
clusters where it is worst, and study the bias-vs-precision tradeoff vs gnn_npe.

Notation follows `8_appendix.tex`:
`m = log10 M200c`, latent mass with population prior `phi(m|z) = N(mu_phi(z), sig0^2)`;
`mu_hat_i` = posterior-mean mass estimate, width `sigma_i`; `ell_i = log10 lambda_phot,i`;
relation mean `ellbar(m,z) = pi0 + Fm (m-m0) + Gz zeta`; calibration map
`mbar(m) = a + b (m-m_ref)`; per-cluster covariance `Sigma_i` with correlation `rho`,
estimator scatter `omega_i^2 = omega0^2 + kappa^2 sigma_i^2`.

## 1. The selection

Keep cluster `i` in the relation fit iff `lambda_i >= lambda_min`, i.e.
`ell_i >= L`, with `L = log10(lambda_min)`. Two things change.

### (a) The richness channel becomes a truncated Gaussian

Conditioned on mass, `ell` is now drawn from a Gaussian renormalised to the
allowed region:

    p(ell | m, z, theta, sel) = N(ell; ellbar(m,z), sigl^2) / S(m,z,theta)   for ell >= L,
                              = 0                                              otherwise,

with the **survival fraction**

    S(m,z,theta) = P(ell >= L | m,z,theta) = 1 - Phi( (L - ellbar(m,z)) / sigl ).

(For the bivariate model, `ellbar` and `sigl` below are replaced by the
*conditional* mean and std of `ell | mu_hat, m`; see §4.)

### (b) The selected population is non-Gaussian in mass

The true masses of clusters that survive the cut are the full population
reweighted by their survival probability:

    phi_sel(m|z)  ∝  phi(m|z) S(m,z,theta).

A Gaussian `phi` times the survival sigmoid is **skewed** — the low-mass tail,
which rarely clears `lambda_min`, is suppressed. This is the non-Gaussianity we
worried about.

## 2. The key simplification: the conditional form absorbs (b)

We never use `phi_sel` directly. Our likelihood is the **conditional**
`p(ell | mu_hat, z, theta)`, which divides out the marginal `p(mu_hat)`. Writing
the selection-corrected joint of a *selected* cluster (the population-level
normalisation `Z = ∫ dm phi(m|z) S(m,z,theta)` makes it a density):

    p(m, mu_hat, ell | z, theta, sel) = phi(m|z) p(mu_hat|m) p(ell|m,z,theta) 1[ell>=L] / Z.

Marginalise `m` and condition on `mu_hat`:

    p(ell | mu_hat, z, theta, sel)
        = [ ∫ dm phi(m|z) p(mu_hat|m) p(ell|m,z,theta) 1[ell>=L] ]
          ----------------------------------------------------------
          [ ∫ dm phi(m|z) p(mu_hat|m) S(m,z,theta)                 ]

The population normalisation `Z` **cancels** between numerator and denominator.
Working through the two integrands:

* **Numerator** — the observed `ell_i` already satisfies `ell_i >= L`, so the
  indicator `1[ell_i>=L] = 1` always. The numerator integrand is therefore
  **identical to the no-cut model**.
* **Denominator** — the inner `ell`-integral over the allowed region gives the
  survival factor, so the mass-channel marginal gains `S`:
  `∫ dm phi(m|z) p(mu_hat|m) S(m,z,theta)`.

So, in the LSE implementation of `8_appendix.tex` Eq. (fwdterms), the **only**
change is one extra additive term in the denominator integrand:

    ell^den_ig  ->  ell^den_ig + ln S(m_g, z_i, theta),
    ell^num_ig  ->  unchanged.

with `ln S(m_g,z_i,theta) = log_ndtr( (ellbar(m_g,z_i) - L) / sigl )`
(`log_ndtr` = log of the standard-normal CDF; note `1 - Phi(x) = Phi(-x)`).

**Consequence we keep `phi` Gaussian.** We do *not* build a non-Gaussian prior;
the skewed `phi_sel` emerges automatically from `phi_Gaussian * S` inside the
denominator LSE. This stays inside the allowed search space (constraint #3: `phi`
Gaussian) while correctly handling the selection.

## 3. Why this should reduce the mamp bias (and the cost)

mamp's mass estimates are catastrophically scattered at low richness/mass (few
member galaxies → dynamical mass is ill-constrained). Those clusters dominate the
low-`ell` end and drag the fitted slope. Cutting them:

* removes the most non-Gaussian, most biased estimates from the relation term;
* **but** shrinks the sample and the mass lever arm → broader `(pi0, Fm, Gz)`
  contours, and pushes the pivot. The survival term `S` is what keeps the fit
  *unbiased under the cut* (it tells the denominator that low-mass clusters are
  under-represented post-selection). Without it the cut biases `Fm` **downward
  (flatter)**: the lower richness cut lifts the apparent `<ell|m>` most at low
  mass (where the relation mean sits closest to `L` and the most clusters are
  removed) and not at all at high mass, so the uncorrected relation looks
  shallower. The Phase B inject-recover gate confirms the sign: truncation-OFF
  pulls an injected `Fm=1.05` down to `0.65`, while truncation-ON recovers
  `1.06`.

The study measures exactly this tradeoff: `d` (tension vs the cut-matched
true-mass reference) and the parameter errors as functions of `lambda_min`, for
mamp vs gnn_npe.

## 4. Bivariate (correlated) case

With correlation `rho`, the relevant survival is that of the **conditional**
`ell | mu_hat, m`, whose mean and std are

    ell | mu_hat, m ~ N( ellbar(m,z) + beta (mu_hat - mbar(m)),  sigl^2 (1-rho^2) ),
    beta = rho sigl / omega_i.

So in the denominator term,

    ln S_i(m_g) = log_ndtr( (ellbar(m_g,z_i) + beta (mu_hat_i - mbar(m_g)) - L)
                            / (sigl sqrt(1-rho^2)) ).

Numerator unchanged (it already evaluates this conditional Gaussian at the
observed `ell_i >= L`). `lambda_min = None` (`L = -inf`) gives `S = 1`,
`ln S = 0`, recovering the current model exactly — the regression test.

## 5. When does the survival correction actually matter?

`S -> 1` (and the correction vanishes) when `L` sits well below the relation mean
for all masses carrying weight, i.e. when `lambda_min` is far into the populated
region. The correction bites when `lambda_min` approaches the bulk of the
richness distribution. Equivalently (via §1b), it bites exactly when `phi_sel`
becomes visibly non-Gaussian. Phase A measures the Gaussianity of `phi_sel(m|z)`
vs `lambda_min` to locate that regime before we fit — if `phi_sel` stays Gaussian
at a given cut, the `S` term is a small correction there; if it skews, `S` is
essential.
