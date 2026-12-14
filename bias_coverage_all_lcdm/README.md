# Coverage-calibrated Omega_m-S8 bias and FoM for all LCDM approximation chains

Task `bias-coverage-all-lcdm-20261212`. Produced by `plot.py` / `plot.ipynb` (identical code, executed
in job 65106893); all numbers are in `results.json` and `results.txt`.

## Question

The paper draft (`paper-accurate-modeling/main.tex` @ 491e77d) quotes, for Roman-Real, Roman-Harmonic,
Rubin-Real and Rubin-Harmonic:

* the Omega_m-S8 bias of `Limber`, `noRSD`, `HMCode`, `Limber+noRSD+HMCode` relative to `Baseline`
  (Table, lines 584-589),
* the bias of the `Baseline` posterior mean relative to the fiducial cosmology (line 620),
* the `Baseline` FoM (line 636).

The paper's bias numbers are the raw Mahalanobis distance r between posterior means, which is not
coverage-calibrated. This folder (1) finds the chains that reproduce every paper number, and
(2) recomputes every bias with the user's coverage-calibrated metric n, plus robustness diagnostics.

## Conventions (skill `posterior-comparison`)

* getdist `ignore_rows` 0.2 (the paper's burn-in; the first 20% of the rows of each chain file), plus 0.3
  as a check. S8 = sigma8 (Omega_m/0.3)^0.5. Means and covariances are weighted, normalised by sum(w).
* `r^2 = dmu^T C_ref^-1 dmu`, `n = sqrt(2) erfinv(1 - exp(-r^2/2))`. Check values: r^2 = 1 gives
  n = 0.515, and r^2 = 2.2958 gives n = 1.000.
  * *Forward* (the paper's direction and the headline): C_ref = C_baseline.
  * *Reverse*: C_ref = C_test.
  * *Fiducial*: the fiducial point against each chain's own mean and covariance.
  * "old r" = the raw r. It is outdated (not coverage-calibrated) and is what the paper prints.
* FoM = 1/sqrt(det Cov(Omega_m, S8)). FoM(Omega_m, sigma8) is also given.
* Fiducial: Omega_m 0.316, sigma8 0.81164266 (S8 0.833005), read from each project's
  `chains/*_baseline_evaluate/1.txt`. It is identical in all 4 projects and equals the old notebooks' value.

## Chains and provenance

Nothing is copied. `plot.py` reads the existing local copies in sibling folders (`../<folder>/data/...`).
`data/SOURCES` (written by `make_sources.py`, job 65052860) lists the sha256, size and mtime of every
file of every copy, and the byte-identical original in an install. All copies are byte-identical to an
original. Primary copies (the ones that reproduce the paper):

| scenario | primary copy | original chains |
|---|---|---|
| Roman-Real | `contours_roman_real_lcdm/data/` | baseline: cocoa_approx `roman_real/chains/roman_lcdm_baseline_mcmc`; approximations: cocoa_caslake `roman_real/chains/roman_lcdm_*_mcmc` (Feb 2026) |
| Roman-Harmonic | `contours_roman_fourier_lcdm/data/` (top level) | cocoa_approx `roman_fourier/chains/roman_lcdm_*_mcmc` (May 2026) |
| Rubin-Real | `contours_lsst_real_lcdm/data/` | cocoa_caslake `lsst_real/chains/lsst_lcdm_*_mcmc` (Feb 2026) |
| Rubin-Harmonic | `contours_lsst_fourier_lcdm/data/` (top level) | cocoa_caslake `lsst_fourier/chains/lsst_lcdm_*_mcmc` (May 2026; 6 files for the approximations) |

Other copies, and what they are:

* **Harmonic chains exist in two versions.**
  * `*_mcmc`: the May 2026 reruns. These are what the paper uses.
  * `*_mcmc_legacy`: the Feb 2026 runs. Their baselines give FoM 2.1e4 (Roman) and 6.3e4 (Rubin), and
    biases that do not match the paper.
  * `FoM_all_lcdm/data/*_fourier`, `contours_all_lcdm/data/*_fourier` and the `legacy/` subfolders hold
    the legacy chains, so `FoM_all_lcdm`'s harmonic numbers are not the paper's.
* **A misplaced copy:** `contours_lsst_real_fourier_lcdm/data/fourier/legacy/lsst_lcdm_baseline_mcmc` is
  the May (new) baseline.
* **Convergence:** every original folder has `.checkpoint` `converged: true` (R-1 0.030-0.049), a
  "The run has converged!" log line, and file row totals equal to the `.progress` N.

Each approximation's `input.yaml` differs from its baseline only in the intended switches
(`adopt_limber_gg` / `adopt_nolimber_gg`, `adopt_RSD_gg/gs`, `non_linear_emul` 1 -> 2), plus the
starting proposal `covmat`, which does not change the posterior.

## Results (ignore_rows 0.2; reverse n and ignore_rows 0.3 are in results.txt)

All 24 paper numbers are reproduced (biases and fiducial values to 2 decimals, FoM to 2 significant digits).

| | Limber | noRSD | HMCode | Limber+noRSD+HMCode | Baseline vs fiducial | FoM(Om,S8) |
|---|---|---|---|---|---|---|
| Roman-Real: old r -> n | 0.73 -> 0.297 | 0.70 -> 0.278 | 0.61 -> 0.215 | 0.96 -> 0.481 | 0.25 -> 0.039 | 29127 (paper 2.9e4) |
| Roman-Harmonic | 0.75 -> 0.314 | 0.75 -> 0.312 | 0.56 -> 0.184 | 1.12 -> 0.626 | 0.18 -> 0.021 | 36784 (3.7e4) |
| Rubin-Real | 1.79 -> 1.274 | 2.05 -> 1.549 | 0.98 -> 0.495 | 2.76 -> 2.292 | 0.07 -> 0.003 | 93212 (9.3e4) |
| Rubin-Harmonic | 1.97 -> 1.461 | 2.31 -> 1.812 | 1.24 -> 0.735 | 3.12 -> 2.669 | 0.11 -> 0.008 | 111233 (1.1e5) |

The paper FoM setting is (Omega_m, S8) with ignore_rows 0.2.
* (Omega_m, sigma8) does not reproduce Roman-Real (3.0e4), Roman-Harmonic (3.8e4) or Rubin-Real (9.6e4).
* ignore_rows 0.3 does not reproduce Rubin-Real (9.4e4).
* The per-file FoM spread, (max-min)/combined, is 10-18% for the baselines, so FoM differences of a few
  percent are not significant.

## Notes on the old notebooks

* The "Fiducial 0.107" printed by `contours_roman_real_fourier_lcdm/plot.ipynb` is mislabelled. The
  notebook zips 10 chains with 7 labels, so the line is the Roman-Harmonic Baseline mean vs the
  Roman-Real Baseline mean, with C_real_base. The next two "Fiducial" lines are harmonic Limber (0.733)
  and noRSD (0.729) vs the real-space baseline. All three are reproduced exactly (results.txt).
* The bias-cell output of `contours_lsst_real_fourier_lcdm/plot.ipynb` is stale: it prints the Roman
  C0 and Roman biases. The paper's Rubin biases come from `contours_lsst_{real,fourier}_lcdm`.

## Caveats

1. **Gaussianity of n.**
   * *Posterior shape:* the weighted mass inside each chain's own 1-sigma / 2-sigma Mahalanobis
     ellipse is 0.671-0.703 / 0.948-0.963 (0.683 / 0.954 for a Gaussian).
   * *Empirical check:* the non-Gaussian version n_emp = sqrt2 erfinv(F) uses F, the baseline-sample
     mass inside the ellipse through the test mean.
   * *Size of the effect:* n_emp differs from n by at most 0.13 (Rubin-Real L+N+H: 2.292 vs 2.163) and
     typically by less than 0.02.
   * n is the headline; n_emp is a diagnostic only.
2. **Monte-Carlo noise (leave-one-chain-file-out).**
   * *Method:* each bias is recomputed with one post-burn-in chain file dropped.
   * *Rubin-Real:* baseline-file drops move n by up to about +0.2/-0.1 (e.g. Limber [1.18, 1.50]).
   * *Other scenarios:* within about +-0.03.
3. **Rubin-Real burn-in sensitivity (flags: n changes by 0.085-0.14 from 0.2 to 0.3).**
   * *Which chain:* it comes from the baseline chain. Its combined Omega_m mean drifts
     0.31540 / 0.31574 / 0.31624 / 0.31644 / 0.31674 for ignore_rows 0.1-0.5 (+0.3 sigma). The
     approximation chains' absolute means stay put (e.g. Limber 0.30789 at 0.2, 0.30793 at 0.3).
   * *Which file:* baseline file `4.txt` sits at (-0.36, -0.24) sigma in (Omega_m, S8) at ignore_rows
     0.2. Dropping it gives Limber n = 1.50 instead of 1.27. At ignore_rows 0.5 the four files agree
     within 0.11 sigma.
   * *No plateau:* Limber n = 1.187, 1.274, 1.390, 1.360, 1.317 for ignore_rows 0.1-0.5.
   * The burn-in convention was not changed. Rubin-Real n values should be read as uncertain by about
     +-0.1-0.2.
4. **Roman-Real Limber+noRSD+HMCode flag (+0.057 from 0.2 to 0.3).**
   * *Which chain:* it comes from the test chain. Its file `2.txt` is offset at ignore_rows 0.1-0.2,
     while the baseline files agree within 0.1 sigma.
   * *Trace:* n = 0.478, 0.481, 0.538, 0.507, 0.501 for ignore_rows 0.1-0.5.
5. **Roman-Real mixes installs** (baseline from cocoa_approx, approximations from cocoa_caslake). See
   `install_check_roman_real.txt` (`check_roman_real_installs.sh`).
   * *Identical:* the dataset file, data vector (the approx file used in Feb is now
     `roman_baseline.modelvector_legacy`, sha256 9406c338...), covariance, mask and both n(z) files.
     Also the likelihood python/yaml (approx git HEAD == caslake working tree), `updated.yaml` apart
     from the switches, and cobaya 3.5.6 / CAMB 1.5.9.
   * *Differs:* `interface.cpp`, but only by two diagnostic Python bindings in caslake.
   * *Not recoverable:* the CosmoLike core compiled in Feb 2026 in either install. Both now point to
     identical May-2026 cores, and caslake keeps a modified `cosmolike_core_legacy`.
6. **noRSD chains were run after a CosmoLike edit.**
   * *Rubin-Real noRSD:* the chain on disk is a forced fresh restart (`cobaya-run ... -f`, job 45935830,
     Feb 24-25). It replaced an earlier converged run (job 45389514, Feb 13-15, a resume). sacct shows no
     requeues, and rows = `.progress` N = 282069.
   * *The edit:* the restart began 36 min after the last edit of caslake
     `cosmolike_core_legacy/cosmolike/cosmo2D.c` (2026-02-24 12:29; uncommitted, a 277-line diff vs its HEAD).
   * *Roman-Real noRSD* also started on Feb 24 (14:59).
   * *Open question:* those baselines and the other approximations ran before that edit. Whether it
     changes anything other than the RSD path is not known.
7. Each per-file FoM is noisy (spread 2-29%).

## How to rerun

```bash
cd /project/chihway/junzhou/plots/bias_coverage_all_lcdm
sbatch run_sources.sbatch        # only if data/SOURCES is missing (it refuses to overwrite)
python build_notebook.py --force # after editing plot.py
sbatch run_plot.sbatch           # kicp, ~2 min with a warm cache
```

* `run_plot.sbatch` runs `plot.py`, executes `plot.ipynb`, and compares the two results.json files
  number by number.
* It also compares the run with the results.json of the last commit (`compare_runs.py --subset`) and
  re-hashes every copy and original listed in `data/SOURCES`.
* It checks that no input folder, the paper, or `~/.cache/getdist_cache` changed, and ends with
  `RESULT: OK|FAILED`.
* It refuses to overwrite results.json/results.txt/run_info.json unless they are committed and
  unchanged, and refuses if `notebook_run/` exists (move it into `logs/` first).
* getdist pickles go to `data/.getdist_cache/getdist-<version>_ignore<r>/` (81 files, 11 GB; gitignored,
  can be deleted at any time).

## Provenance of the committed results

* Job 65106893 (kicp, midway3-0222, 2026-12-13). Logs in `logs/` (gitignored).
* plots repo @ fb9d28b + this update. Chain repos are logged at the top of `logs/run_plot_65106893.out`.
* The first run (job 65053000, `no_cache=True`, commit fb9d28b) gave identical numbers for every key it
  had (2692 of 2692 exact).
