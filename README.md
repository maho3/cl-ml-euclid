# cl-ml-euclid

Code for *Euclid preparation: Spectroscopy constrains the cluster mass–richness relation*
(Ho et al.). Dynamical mass estimates for AMICO-detected clusters in Flagship 2 (FS2)
mocks, with classical and machine-learning models. The mass posteriors are then used
to calibrate the photometric-richness–mass relation.

Survey settings: `wC50`, `wC100`, `dC50`, `dC100` (Wide or Deep, 50% or 100% spectroscopic
completeness). Processed data: `data/processed/APR24<setting>/`.

## Layout

| Path | What it is |
|---|---|
| `preprocessing.ipynb` | Builds `data/processed/APR24*` from the April 2024 AMICO catalog |
| `run_gnn.py`, `run_gnn_optuna.py` | Graph-Net training (and hyperparameter search) |
| `run_ml_models.py` | Galaxy-Net / Summary-Net training (`--model gals_nle`, `summ_nle`) |
| `run_baselines.py` | M–σ and M–λ_spec baselines (linear regressions on cylinder-membership σ_v, λ_spec) |
| `tools/`, `configs/` | Shared library (catalog, networks, plotting) and model configs |
| `jobs/` | Shell drivers looping over settings and folds |
| `paper.ipynb` | Paper figures and Table 1 metrics |
| `euclid_stylesheet_v2.mplstyle` | Plot style |
| `mcmc_tests/` | Mass–richness calibration (see below) |
| `archive/` | Superseded or one-off material, kept for reference (see below) |
| `data/`, `saved_models/`, `figures/`, `diagram/` | Large or generated files, not tracked by git |

## Mass–richness calibration (`mcmc_tests/`)

The adopted likelihood is **Model 5**: a forward model for richness given mass,
with a redshift-dependent mass prior, a calibration map from true to estimated
mass, and a correlation ρ between the mass-estimate and richness residuals. ρ is
calibrated on a 10% subset of clusters with known true mass. The derivation and
results are in `mcmc_tests/COLLAB_report.md`.

- **Core:** `data.py`, `fit.py`, `compare.py`, `gates.py`, `checks.py`, `synth.py`,
  `two_stage.py`, `likelihoods/{base,bivariate,forward_cal}.py`
  (`forward_cal.py` provides the true-mass reference fit and Model 4).
- **Collaborator report:** `collab_run.py`, `collab_final.py`, `collab_plots.py`,
  `legacy_models.py` (Models 1–3), `COLLAB_report.md`, `plots/`, `graphs/`.
  Results go to `collab_results/` (not tracked by git).
- **Studies** (`mcmc_tests/studies/`), each self-contained:
  - `likelihood_search_2026_06/`: the June 2026 search for a forward likelihood.
    Everything assuming independent errors failed; the bivariate ρ model passed.
    Ledger: `RESULTS.md`; write-up: `REPORT.md`; v2–v7 notebooks in `notebooks/`.
  - `richness_cut_2026_07/`: minimum-λ_phot cut with a truncated likelihood
    (`MATH.md`). A cut at λ_phot ≥ 20 fixes MAMPOSSt (tension 7.4 → 1.2) but makes
    Graph-Net worse.
  - `mamposst_rerun_2026_07/`: Model 5 on Lorenzo's 1 Jul 2026 MAMPOSSt masses
    (still failing, tension 4.5), plus MAMPOSSt-vs-Graph-Net diagnostics.

Run from the repo root, e.g. `python -m mcmc_tests.collab_final` or
`python -m mcmc_tests.studies.richness_cut_2026_07.phaseC_scan`.
Conda environment: `cl-ml-euclid`.

## MAMPOSSt versions in `saved_models/`

| Folder | Notes |
|---|---|
| `mamposst_newprior_dec1824/` | **Used by the paper** (old Table 2), `paper.ipynb` and the Model 5 final fits |
| `mamposst_fixed_jul0126/` | Lorenzo's 1 Jul 2026 rerun with the prior fixed (Deep 100% only); used by `studies/mamposst_rerun_2026_07` |
| `mamposst`, `mamposst ideal`, `mamposst_dC100_old`, `mamposst_nov1324`, `mamposst_dec1224` | Earlier runs, superseded |

Lorenzo's November 2026 runs for Wide 100%, Wide 50% and Deep 50% (`MAM_*_summary.dat`,
emailed 4 Nov 2026) are not yet in the repo.

`data/processed/AMICO*` is the pre-April-2024 catalog, superseded by `APR24*`.

## Archive (`archive/`)

- `mcmc_inverse_model_old_table2.py`, `saved_samples/`: the old inverse mass–richness
  MCMC behind the current Table 2 (being replaced by Model 5).
- `run_baselines_v0_own_membership.py`, `run_base_odr.py`: earlier baseline variants.
- `old/`, `images/`, `configs/old/`, `test_*.ipynb`, `pres.ipynb`, `parse_bibtex.ipynb`,
  `style.mcstyle`, `custom.job`: 2023–2025 development material.
- `sent_to_collaborators/`: one-off scripts and figures shared by email.

## Known issue

`run_baselines.py` takes log10 of λ_spec twice in the M–λ_spec fit (lines 77–79),
so the saved M–λ_spec outputs regress mass on log(log λ_spec). Confirmed on 2026-12-16
by reproducing the saved coefficients. Fixing it requires re-running the baselines,
then Table 1 and the M–λ_spec calibration.
