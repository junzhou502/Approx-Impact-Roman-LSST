# Roman real-space LCDM 3x2pt: Limber vs baseline, EE2-box priors vs DES Y6 priors

Task `roman-desy6-vs-ee2box-contours-20261212`, **version 2** (2026-12-12, job 65049381).

This folder compares the Omega_m-S8 posteriors of four CoCoA chains. It gives one contour figure,
the Figure of Merit (FoM) of each chain, and the Limber-vs-baseline 2D **bias significance** for
each prior set.

Version 2 changes the bias metric, at the user's decision. The significance is now based on
posterior means, the same quantity for the tested point and for the reference. The version-1 metric
(DES Y6, based on the 2D peak) is kept only in a separate "not used (superseded)" section of
`results.txt` / `results.json`. Version 1 is archived in `v1_peak_based_65048551/`.

**Location.** The user moved this folder on 2026-12-12 at 14:47 from
`/project/chihway/junzhou/contours_roman_desy6_comparison` to
`/project/chihway/junzhou/plots/contours_roman_desy6_comparison`. Job logs before the move refer to
the old path: `logs/*65047862*`, `*65048076*`, `*65048551*`, `diagnostics/`, `run1_*`, `run2_*` and
`v1_*`. Since version 2, `plot.py` and `run_plot.sbatch` find their folder themselves: `plot.py` uses
its own location, and the batch script uses the folder it is submitted from.

## Bias significance (main metric)

    r^2 = dmu^T C_ref^-1 dmu,   dmu = mean_test - mean_ref  in (Omega_m, S8)
    n   = sqrt(2) erfinv(1 - exp(-r^2/2))

C_ref is the weighted Cov(Omega_m, S8) of the reference chain, and the means and covariances use the
same post-burn-in samples (getdist `ignore_rows` 0.3). For a 2D Gaussian reference posterior,
1 - exp(-r^2/2) is the probability enclosed by the contour through the tested point. So n = 1 means
the point lies on the 68.3% contour, and n = 2 means the 95.4% contour.

n is exact for Gaussian posteriors and approximate for non-Gaussian ones. The DES Y6-prior baseline C
is the most skewed: its mean and its 2D peak differ by 0.0025 in Omega_m. The raw Mahalanobis distance
r is listed for reference and labelled "outdated (not coverage-calibrated)". It was the old
notebook's number, and for a 2D Gaussian r = 1 encloses only 39.3%.

Why not the 2D peak (version 1): the peak of getdist's smoothed density is a single cell of a
kernel-smoothed 256x256 histogram. It depends on the grid and on the smoothing scale, and it is noisy
when estimated from samples. Means and covariances are stable sample averages.

| case | test | reference | n [sigma] | outdated Mahalanobis r |
|---|---|---|---|---|
| **Limber vs baseline, EE2-box priors** | B mean | A | **0.297** | 0.729 |
| **Limber vs baseline, DES Y6 priors** | D mean | C | **0.249** | 0.662 |
| reverse, EE2-box | A mean | B | 0.322 | 0.763 |
| reverse, DES Y6 | C mean | D | 0.275 | 0.699 |
| fiducial vs A (baseline, EE2-box) | fiducial | A | 0.040 | 0.255 |
| fiducial vs B (Limber, EE2-box) | fiducial | B | 0.175 | 0.546 |
| fiducial vs C (baseline, DES Y6) | fiducial | C | 0.314 | 0.752 |
| fiducial vs D (Limber, DES Y6) | fiducial | D | 0.444 | 0.916 |

The reverse direction gives larger n because B and D have slightly smaller covariances (higher FoM)
than A and C.

## FoM and posterior summaries (unchanged from version 1)

| | Baseline, EE2-box (A) | Limber, EE2-box (B) | Baseline, DES Y6 (C) | Limber, DES Y6 (D) |
|---|---|---|---|---|
| FoM(Omega_m, S8) | 29130.0 | 30848.1 | 28349.2 | 30542.7 |
| FoM(Omega_m, sigma8) | 29912.5 | 31314.4 | 29130.4 | 30835.9 |
| per-chain FoM(Om,S8) (max-min)/combined | 0.110 | 0.053 | 0.109 | 0.075 |
| Omega_m mean +- sd | 0.31772 +- 0.00941 | 0.31101 +- 0.00913 | 0.31387 +- 0.00989 | 0.30823 +- 0.00932 |
| S8 mean +- sd | 0.83284 +- 0.00450 | 0.83152 +- 0.00452 | 0.82990 +- 0.00436 | 0.82966 +- 0.00426 |

FoM changes in (Om, S8) / (Om, sigma8):

| comparison | FoM(Om, S8) | FoM(Om, sigma8) |
|---|---|---|
| Limber vs baseline, EE2-box (B/A) | +5.9% | +4.7% |
| Limber vs baseline, DES Y6 (D/C) | +7.7% | +5.9% |
| DES Y6 vs EE2-box priors, baseline (C/A) | -2.7% | -2.6% |
| DES Y6 vs EE2-box priors, Limber (D/B) | -1.0% | -1.5% |

The FoM of the four chain files of one run scatters by 5-11% (max-min over combined), so all of
these changes are within or close to the chain-to-chain scatter. The script checks that the FoMs and
the Mahalanobis r^2 equal the version-1 values: max |dFoM| = 4.8e-5, which is the 4-decimal rounding
of the v1 table, and max |d r^2| = 3.8e-9 -> PASS.

## Inputs (read in place; never copied or modified)

| key | chain folder | install | converged |
|---|---|---|---|
| A | `/project/chihway/junzhou/cocoa_approx/Cocoa/projects/roman_real/chains/roman_lcdm_baseline_mcmc` | cocoa_approx | 2026-02-03, R-1 0.0357 |
| B | `/project/chihway/junzhou/cocoa_caslake/Cocoa/projects/roman_real/chains/roman_lcdm_limber_mcmc` | cocoa_caslake | 2026-02-03, R-1 0.0302 |
| C | `/project/chihway/junzhou/cocoa_approx/Cocoa/projects/roman_real/chains/roman_lcdm_desy6_baseline_mcmc` | cocoa_approx | 2026-10-29, R-1 0.0435 |
| D | `/project/chihway/junzhou/cocoa_approx/Cocoa/projects/roman_real/chains/roman_lcdm_desy6_limber_mcmc` | cocoa_approx | 2026-11-08, R-1 0.0496 |

(R-1 from the last line of each `.progress`.) sha256 of the chain files (job 65049381,
`logs/protected_sha256_before_65049381.txt`, identical before and after every job):

```
A 1.txt 2d2f17e8f1579a940bfe4e86183d2b06d3c634b9a92980e95adba1b05e48f544
A 2.txt ad143adac252fcb5a7eac6dfec8eb31da7203b7d004fd79e4eec00357edd7e70
A 3.txt f285d058e098916907ab82503e1f68ea9fcada611b683ae1f505df3aa2716008
A 4.txt 42a54e3b301966bbdd6befc973cbf2a5a602b0262fa1445696435ac9358d6364
B 1.txt 5b131bf78cfcedcb46778312a07292af1e8192075f13a816f61fa9e618328a28
B 2.txt bed647719ef878e568f79bb67d9a9832a8825c1eb0f9c448e1705f5fe33e360e
B 3.txt 15816d2508ebf4bcd3b7057aabc4e83300a8482c4939777b9e38880bf3689c0e
B 4.txt da29078d9ec74a61916b779ac8c7e0a796ef7005114152473c513a33925ffc97
C 1.txt 2bafd403e305cfae8a9769ec449c137af0eb7fc5633f496ceb149182af15d954
C 2.txt 964169af72c3ca1216637e501d1d755cfef66a855b08e1e2facb03dcb888f2f8
C 3.txt 99428c2b945f687471c68bb7a3419bd8ec67ad540f0cd673f4e1cb79d830b72b
C 4.txt 91067a6bbc0c3346f3683d6dc58be5b1948875ee14a977b40d86dbcc9e386471
D 1.txt a517b87f99f078e2fd71f29be88863c7e0203fd8ab4c2822ceacd6edb23d202d
D 2.txt f8494533ba002fd03937116625ee6f7df9ee7d723a8d738af9f6be880335f3bb
D 3.txt e208d538fe65fa0bca28adf70b77978e97257b8f9d3135e47441cd2d0c7efc04
D 4.txt d76c39569da1efb200b559573dfa364ade182f2c754c3ccd53fdb2513bf696d3
fiducial chains/roman_baseline_evaluate/1.txt (cocoa_approx roman_real) bed21a92c5562bc5402c8509d6bec50a260ea4f1af7a29c4cbe167f3cbdc498b
```

A and B are the chains of the old notebook `/project/chihway/junzhou/plots/contours_roman_real_lcdm/plot.ipynb`:
its `data/roman_lcdm_{baseline,limber}_mcmc/{1..4}.txt` are byte-identical (`cmp` in every job).

Fiducial: omegam 0.316, sigma8 0.81164266, S8 = sigma8 (omegam/0.3)^0.5 = 0.833005.
A/B and C/D were fitted to two versions of the data vector (`roman_baseline.modelvector`,
regenerated 2026-05-06; the A/B version is now `roman_baseline.modelvector_legacy`), whose
difference is chi2 = 2.8e-5 (masked), with the same fiducial.

### D: two writers appended to the same files

After Slurm node failures, two cobaya instances appended to the D chain files at the same time.
The files hold 561787 rows, while cobaya's own counter (`.progress`, last N) is 550578. All rows
are well-formed and unique, and the per-parameter chain means agree. D is used as is (30% of the
rows of each file removed as burn-in, like the other chains). Its per-chain FoM spread (7.5%) is
no larger than that of the other runs.

### Configuration differences (`input.yaml`, diffed in this task)

* A vs B: identical except `adopt_limber_gg: 0` (A, non-Limber galaxy clustering) vs `1` (B, Limber).
* C vs D: identical except `adopt_nolimber_gg: 1` (C, non-Limber) vs `0` (D, Limber)
  (and `max: 5` vs `max: 5.0` for As_1e9).
* A vs C (narrow vs DES Y6 set):
  * Priors: As_1e9 [1.7, 2.5] -> [0.5, 5]; ns [0.92, 1.0] -> [0.93, 1.0]; H0 [61, 73] -> [58, 80];
    omegab [0.04, 0.06] -> [0.03, 0.07]; omegam [0.24, 0.4] -> [0.1, 0.6]; lens galaxy bias
    roman_B1_1..10 upper bound 2 -> 3 (lower bound 0.8 in both). The narrow set is the
    EuclidEmulator2 parameter box.
  * `non_linear_emul`: 1 (EuclidEmulator2 boost) for A/B, 2 (CAMB HMcode2020) for C/D. The data
    vectors were made with EE2 in both cases, so A/B fit an EE2 model to EE2 data, and C/D fit an
    HMcode2020 model to EE2 data.
  * Projection switches: A/B use the older key set `adopt_limber_gg` / `adopt_limber_gs: 1`
    (galaxy-galaxy lensing in Limber). C/D use the current key set `implement_bin_average: 1`,
    `lmax_nolimber: 150`, `adopt_nolimber_gg`. The current cocoa_approx roman_real likelihood only
    accepts the new keys, so A was produced by an earlier version of that project code; B by the
    cocoa_caslake roman_real code, which accepts the old keys.
  * Install: A, C, D cocoa_approx (`amd`); B cocoa_caslake (Cascade Lake).
  * Sampler: identical (cobaya mcmc, Rminus1_stop 0.05, 4 MPI chains).

## Conventions and methods

* getdist `loadMCSamples(folder + '/', settings={'ignore_rows': 0.3, 'contours': [0.68, 0.95]},
  no_cache=True)`. With `no_cache=True`, getdist writes no cache file next to the chains.
  S8 = sigma8 (omegam/0.3)^0.5 is added with `addDerived`, followed by `updateBaseStatistics()`,
  because in getdist 1.6.2 `samples.index` is stale after `addDerived`.
* FoM = 1/sqrt(det Cov) of (omegam, S8) and of (omegam, sigma8), from the weighted post-burn-in samples
  (getdist `cov`, normalised by the sum of weights). The per-chain FoM uses `getSeparateChains()`.
* Bias significance: as defined above (`plot.py` section 5, `bias_mean`; P = -expm1(-r^2/2)).
* **Old-notebook reproduction** (unchanged; it proves A and B are the old notebook's chains). Settings:
  ignore_rows 0.2, posterior means, metric C0 = Cov_A(omegam, S8). It reproduces the printed values to
  within 0.65 of half a unit in the last printed digit, with getdist 1.6.2 (cocoa env) and with getdist
  1.7.5 (`plot_dist`, the old notebook's kernel; `logs/old_check_getdist-1.7.5.json`):
  * C0 = [[8.89152567e-05 2.50853427e-05] [2.50853427e-05 2.03337474e-05]];
  * Baseline chi2_bias = 0.06279321 (0.25058573 sigma);
  * Limber chi2_bias = 0.53261233 (0.72980294 sigma).
* **Not used (version 1, superseded): the peak-based DES Y6 metric.** This was re-implemented from
  DES Y6 `postprocessing/bias_functions.py` (`calculate_bias_2d`), which was only read, never run.
  * Definition: the point is the maximum of the Limber chain's smoothed 2D density grid. P is the
    probability enclosed by the baseline contour that passes through that point, and n = sqrt(2) erfinv(P).
  * Two implementations were used: a direct inverse of `getContourLevels`, and a contour-distance search.
    They agree to 0.0008 sigma. A Gaussian known-answer test agrees to 0.012.
  * Values: B peak in A 0.294, D peak in C 0.142 sigma.
  * These numbers are kept in `results.txt` / `results.json` under "not used". They are not the bias
    significance of this analysis.
  * The 2D density grids are still computed, because the figure uses them for the baseline outlines.

## Figure

`roman_real_lcdm_om_s8_limber_vs_baseline_ee2box_vs_desy6.{pdf,png}`: house style (`contour-plot-style`),
68% and 95% contours.
* Colours: orange = EE2-box priors, plum = DES Y6 priors.
* Baselines are filled with solid outlines; Limber chains are dashed lines.
* `x` marks the posterior means, which are the points the bias significance uses.
* The fiducial is drawn as grey dashed cross-hairs.
* The legend labels quote n for each Limber chain relative to its baseline: 0.30 sigma (EE2-box) and
  0.25 sigma (DES Y6).
* Line width is 2.0 instead of the skill's 2.5, because eight contour lines overlap in one
  column-width panel.
* Changes from version 1: the bias labels now use the mean-based n; the Limber-peak markers are
  removed; the panel label is on two lines so that it no longer crosses the fiducial line.

## Files

* `plot.py`: the program. `plot.ipynb` is generated from it by `build_notebook.py`, so it holds the
  same code split into cells, with explanatory markdown.
  * The notebook is executed in the job with `jupyter nbconvert --execute --inplace`, using nbconvert
    from env `ml-3.11` and the kernel `cocoa` (conda env `cocoa`, getdist 1.6.2).
  * The notebook writes its outputs to `notebook_run/`.
  * `compare_runs.py` checks that every number in `notebook_run/results.json` equals `results.json`.
    All 542 numbers are identical, and `results.txt` is identical too.
* `results.txt` is the readable table; `results.json` holds all numbers. The main metric is under
  `[bias_significance]` / `bias_significance`. The version-1 numbers are under
  `not_used_peak_based_y6_superseded`.
* `run_plot.sbatch` (kicp/kicp/kicp, 4 cores, 32G). Submit it from this folder. The job:
  * logs provenance;
  * records sha256 of the protected inputs before and after the run;
  * compares the chains with the old-notebook copies (`cmp`);
  * runs `plot.py`, the getdist-1.7.5 old-notebook check and the notebook;
  * compares the script and notebook outputs and scans the logs for errors.
* `logs/`: per-job logs, protected-input sha256 lists and chain-folder listings, for every job.
* `v1_peak_based_65048551/`: version 1 (job 65048551), moved here unchanged: figure, results,
  `plot.py`, executed `plot.ipynb`, `notebook_run/`, README, `run_plot_v1.sbatch` and the v1
  `old_check_getdist-1.7.5.json`. The v2 check file is byte-identical to it.
* `run1_65047862_FAILED_y6search/`, `run2_65048076_superseded_no_inline_figure/`, `diagnostics/`:
  history of version 1. Run 1 failed on a matplotlib path-simplification bug in the Y6 contour
  search, which was then fixed. Run 2 was superseded only because the executed notebook showed no
  inline figure. The v1 README in `v1_peak_based_65048551/` has the details.

## Provenance (job 65049381)

| repo | branch | SHA | `git status --porcelain` lines |
|---|---|---|---|
| /project/chihway/junzhou/cocoa_approx | main | cf50828d2f16eb3a55384a1059f2ae556191ed44 | 2 |
| cocoa_approx/Cocoa/projects/roman_real | main | 34e83322e81c4af13dc29ce07589298972de6961 | 63 |
| /project/chihway/junzhou/cocoa_caslake | HEAD (detached) | ecab624dc1319952eaf1e3ab138b53c3df2d57b3 | 8 |
| cocoa_caslake/Cocoa/projects/roman_real | main | a333e380380f1096b30e029520306085e1a383d3 | 103 |

These are the repository states at analysis time, not at chain-production time. The chains' `chains/`
folders are not tracked by git.

Software: python 3.10.18, numpy 1.26.3, scipy 1.12.0, matplotlib 3.10.1, getdist 1.6.2.
