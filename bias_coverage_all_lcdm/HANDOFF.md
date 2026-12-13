# HANDOFF: bias-coverage-all-lcdm-20261212 (paused 2026-12-12 ~17:10 CST, at the user's power-off)

Operator: pipeline-operator (agent A). Status at pause: **computation DONE and validated; deliverables
README.md, memory note and the operator report not yet written.** No job is running or pending.

## Jobs (both finished, kicp/kicp, midway3-0222, Gold 6248R)
| job | script | result | logs |
|---|---|---|---|
| 65052860 | `run_sources.sbatch` -> `make_sources.py` | `RESULT: OK` (1179 files hashed, SOURCES 897 lines) | `logs/run_sources_65052860.{out,err}`, `logs/make_sources_65052860.log` |
| 65053000 | `run_plot.sbatch` (plot.py, notebook, compare, re-hash) | `RESULT: OK` (17:09:32) | `logs/run_plot_65053000.{out,err}`, `logs/plot_py_65053000.log`, `logs/nbconvert_65053000.log`, `logs/compare_runs_65053000.log`, `logs/verify_sources_65053000.log`, `logs/input_dirs_ls_{before,after}_65053000.txt` |

Job 65053000 checks: plot.py `SCRIPT_RESULT: OK`; notebook executed, 0 error outputs; script vs notebook
results.json IDENTICAL (2692 numbers, all exact), results.txt identical; all 1179 copies/originals
re-hashed unchanged; input folders (ls -la) and paper main.tex unchanged; 0 getdist cache files;
error scan clean.

## Files written (all in this folder)
make_sources.py, run_sources.sbatch, plot.py, build_notebook.py and compare_runs.py (both copied
unchanged from ../contours_roman_desy6_comparison), run_plot.sbatch, plot.ipynb (executed),
results.json (sha256 b6b8a79a134e0ca5b294be0d466d704af2e30c04ced89aa0b6f3ed3f52bfcac7),
results.txt (7e3f7398079ba78ade1096ee98a43cf1fc217d0264283953101e17e1ae8287cd), run_info.json,
notebook_run/{results.json,results.txt,run_info.json}, data/SOURCES (a2522c951b29c4f751fc6e27b209e653bf6cf9ae2ce94aa26e073a80399c37ac), logs/.
Nothing outside this folder was written. Nothing was copied (chains are read in place via ../<folder>/data/...).

## Findings
* **24/24 paper numbers reproduced** (bias old r to 2 dp, baseline-vs-fiducial to 2 dp, FoM to 2 s.f.),
  with the *primary* copies: `contours_roman_real_lcdm/data`, `contours_roman_fourier_lcdm/data`
  (top level, May 2026 runs), `contours_lsst_real_lcdm/data`, `contours_lsst_fourier_lcdm/data`
  (top level, May 2026 runs, 6 files for the 4 approximations). Table: results.txt "PAPER SYNC".
* New metric n (forward, C_base, ignore_rows 0.2) for Limber / noRSD / HMCode / L+N+H:
  Roman-Real 0.297 0.278 0.215 0.481; Roman-Harmonic 0.314 0.312 0.184 0.626;
  Rubin-Real 1.274 1.549 0.495 2.292; Rubin-Harmonic 1.461 1.812 0.735 2.669.
  Baseline vs fiducial n: 0.039, 0.021, 0.003, 0.008. Reverse n and 0.3 values in results.txt.
* **FoM setting**: paper FoM = (Omega_m, S8), ignore_rows 0.2, primary baselines: 29127 / 36784 / 93212 /
  111233. (Omega_m, sigma8) fails for Roman-Real (3.0e4), Roman-Harmonic (3.8e4), Rubin-Real (9.6e4).
  ignore_rows 0.3 fails Rubin-Real (9.4e4). Legacy harmonic baselines give 2.1e4 / 6.3e4 (not the paper).
* **Copies**: every copy is byte-identical to an original chain folder (SOURCES `match=identical`, 797
  files). Distinct versions: Roman-Real and Rubin-Real 1 each; Roman-Harmonic and Rubin-Harmonic 2 each
  (`*_mcmc` = May 2026 rerun = paper; `*_mcmc_legacy` = Feb 2026 run). `FoM_all_lcdm/data/{roman,lsst}_fourier`
  and `contours_all_lcdm/data/*_fourier` hold the **legacy** harmonic chains (so the FoM_all_lcdm figure is
  not what the paper text quotes). `contours_lsst_real_fourier_lcdm/data/fourier/legacy/lsst_lcdm_baseline_mcmc`
  is actually the NEW baseline (misplaced). Originals: roman_real baseline = cocoa_approx, roman_real approx
  = cocoa_caslake; roman_fourier = cocoa_approx; lsst_real, lsst_fourier = cocoa_caslake.
* Fiducial omegam 0.316, sigma8 0.81164266 from each project's `chains/*_baseline_evaluate/1.txt`
  (= notebooks' values) for all 4 scenarios.
* "Fiducial 0.107" in contours_roman_real_fourier_lcdm/plot.ipynb = Roman-Harmonic Baseline mean vs
  Roman-Real Baseline mean with C_real_base (mislabelled by zip truncation); next two "Fiducial" lines are
  harmonic Limber (0.733) and noRSD (0.729) vs the real baseline. Recomputed exactly.
* contours_lsst_real_fourier_lcdm/plot.ipynb bias-cell output is stale: it prints the Roman C0 and Roman
  biases (not used by the paper).
* input.yaml diffs: each approximation differs from its baseline only in the intended switches (plus the
  proposal `covmat`, which does not change the posterior).
* Convergence: all 30 original folders `.checkpoint converged: true`, R-1 0.030-0.049; converged log lines
  found in sbatch/<run>/*.out (legacy runs: logs ambiguous, see results.txt CONVERGENCE).
* NumPy recomputation (baseline + L+N+H per scenario) matches getdist, max rel diff 2.8e-10.
* Burn-in flags (11): Rubin-Real n moves 0.085-0.14 between 0.2 and 0.3 for all 4 approximations
  (e.g. Limber 1.274 -> ~1.39); Roman-Real L+N+H +0.057/+0.059; Rubin-Harmonic L+N+H reverse +0.052.
  Rubin-Real baseline FoM 93212 -> 94348.
* Gaussianity: cov68/cov95 columns in results.txt (weighted mass inside own 1/2-sigma ellipse) — not yet reviewed.

## Open items / caveats to report
1. `data/`, `logs/`, `notebook_run/` of this folder are **not** covered by plots/.gitignore
   (`git check-ignore` rc=1; .gitignore lists data/ per folder). Report; propose `*/data/`, `*/logs/`,
   `*/notebook_run/` (do not edit .gitignore unasked).
2. Review cov68/cov95 and skewness columns for non-Gaussianity before quoting n as exact.
3. Rubin-Real burn-in sensitivity (flags above) must be stated as a caveat.
4. No summary figure made (optional; skipped).

## getdist cache correction (coordinator, 2026-12-12, after job 65053000)
* Job 65053000 used `loadMCSamples(..., no_cache=True)`: 60 loads in plot.py + 60 in the notebook
  (30 chain versions x ignore_rows 0.2/0.3; roots = the `representative` paths in results.json `sources`).
  In getdist 1.6.2 the cache lives in `getdist.cache_dir` (default `~/.cache/getdist_cache/`), name
  `_<md5(abspath(chain folder))[:10]>.py_mcsamples`, and `no_cache=True` deletes an existing file of that name.
* Check done (login node, read-only): none of the 30 cache names of these loads exists in
  `~/.cache/getdist_cache/` now, and that directory's mtime is 2026-09-10 02:16:47 (45 files), i.e. no file
  was created or deleted there today. So no pre-existing pickle was removed by job 65053000 (XDG_CACHE_HOME unset).
* plot.py has been **edited after the run** (no new job): `no_cache=True` removed; each worker sets
  `getdist.cache_dir = data/.getdist_cache/getdist-<version>_ignore<r>` (asserted inside this folder's data/),
  as in ../contours_roman_desy6_comparison/plot.py ~168-178. plot.py sha256 now
  492765b5e3d30d452f3b6795caf45897255ccc0bd199454620205d7b292404d2 (was 232b4303... in job 65053000).
  The shipped plot.ipynb / results.* / notebook_run/ were produced by the OLD plot.py, so they must be
  regenerated: `python build_notebook.py --force`, move the old results.json/results.txt/run_info.json/
  notebook_run aside (run_plot.sbatch refuses to overwrite; folder is untracked in git, so ask the user
  whether to commit or archive the current state first), then `sbatch run_plot.sbatch`. Expected: identical
  numbers (the cache only changes I/O). Re-read posterior-comparison skill sec. 6 (updated) before that.
* The cache will make data/ hold ~GB of pickles (quota nearly full: check `quota` first).

## Exact next steps
0. Do the getdist-cache rerun above (after user/supervisor OK on archiving the current products).
1. Read results.txt fully (Gaussianity, per-file FoM spreads, convergence section).
2. Write README.md (question, chains + provenance table, conventions -> posterior-comparison skill,
   headline numbers, caveats incl. Gaussianity of n and burn-in flags, how to rerun:
   `sbatch run_sources.sbatch` only if data/SOURCES absent, then `sbatch run_plot.sbatch`; the sbatch
   refuses to overwrite results.json/results.txt/notebook_run).
3. Add memory note `.claude/agent-memory/pipeline-operator/bias-coverage-all-lcdm.md` + MEMORY.md index line.
4. Return the operator report (STATUS DONE if README done) with the paper_sync table from results.txt.
No commits, no pushes, no further jobs needed.
