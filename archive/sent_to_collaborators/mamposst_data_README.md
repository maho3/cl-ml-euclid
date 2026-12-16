# dC100 data for the MAMPOSSt bias study

Euclid Flagship-2 mock, "deep" survey, 100% completeness (dC100): 2014 clusters
(141357 member galaxies). Masses are $\log_{10}[M_{200c}/(h^{-1}M_\odot)]$; `.npy`
load with `np.load`. `_batch` files are per-cluster; files without `_batch` are the
per-galaxy versions. Join the two directories on the AMICO cluster ID.

## `data/processed/APR24dC100/` (processed catalogue)

- `theta_batch.npy` — true mass, $\log_{10}M_{200c}$
- `metas_batch.npy` — 6 columns `[z_dC100, lambda_phot, z_true, z_phot, sigma_v, N_spec]`: cluster redshift (deep-100% realisation), AMICO photometric richness, true and photometric cluster redshift, gapper velocity dispersion [km/s] of cylinder-cut members, and the number of those members
- `ids_batch.npy` — AMICO cluster ID
- `folds_batch.npy` — 10-fold cross-validation index (0–9)
- `x_batch.npy` — object array of per-cluster galaxy tables, each `(N_gal, 4)`; the 4 galaxy features are AMICO-centred projected position `x, y` [Mpc/h], line-of-sight velocity [km/s], and AMICO membership probability
- `x_sum.npy` — per-cluster summaries: `[sum, mean, std, median, min, max]` of the 4 galaxy features, plus `N_gal` as the last column
- `theta.npy`, `ids.npy`, `folds.npy`, `x.npy` — the per-galaxy versions of the above

## `saved_models/mamposst_newprior_dec1824/` (MAMPOSSt fits)

- One space-delimited `.dat` per survey config; `result_MockFS_NewAMICO_deep100.dat` is dC100 (1530 clusters)
- Columns: `#ClusterID, r200MAM, r200low(68), r200up(68), r200low(95), r200up(95), r200True, z, Good68, Good95, NGal, -log(P)min, richness`
- `r200*` are MAMPOSSt $r_{200}$ estimates [Mpc/h] (best-fit, 68/95% bounds, truth); convert to mass with $\log_{10}M_{200c} = (\log_{10}r_{200} + 5.30640)/0.36752$
- `Good68/95` are convergence flags; `NGal` is the number of members used

## Plot

`plot_mamposst_lambda_mass.py` makes the $\lambda_{\rm phot}$–$M_{200c}$ scatter
(true masses as blue ×, MAMPOSSt 68% bars as red, joined on cluster ID)
→ `mamposst_lambda_mass.png`.
