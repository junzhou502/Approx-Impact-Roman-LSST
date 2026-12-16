# paper_chain_inventory

Which MCMC chains are behind the paper draft (`paper-accurate-modeling/main.tex` @ 491e77d), where each
one lives, how and when it was run, and whether every figure and chain-based number in the paper is
made by a program that reads the right chains. Task `chain-inventory-paper-20261214`.

## Files

| file | content |
|---|---|
| `inventory.md` | the inventory for humans: one row per chain folder (20 primary chains first, then 10 superseded harmonic versions, 6 analysis-choice chains, 1 non-MCMC input), the git state at run time, likelihood input files changed after a run started, and per-chain details |
| `figure_audit.md` | every `\includegraphics` and every chain-based number in the paper: the plot folder, the program/cell, the chains it reads, and the status (OK / WRONG CHAINS / CANNOT TRACE); plot folders that read chains but feed nothing in the paper |
| `inventory.json` | every field of both, machine-readable |
| `make_inventory.py` | the program (read-only for everything outside this folder) |
| `run_inventory.sbatch` | the Slurm job that runs it (kicp, about 1 min) |
| `mask_split_check.py`, `run_mask_split_check.sbatch` | audit follow-up for point 4: splits the Rubin-Harmonic baseline at the 2026-05-13 13:04 resume and compares the two parts; checks the likelihood inputs of every scenario between the baseline and the approximation runs (kicp, about 30 s) |
| `mask_split_check.txt`, `mask_split_check.json` | its results (job 65181669) |
| `data/HASHES_extra` | sha256 and row counts of chain files that `../bias_coverage_all_lcdm/data/SOURCES` does not cover (the analysis-choice copies and their originals, the chi2_over_cosmology inputs); written once by job 65180653 |
| `logs/` | job logs; `run1_65180653/` ... `run3_65180879/` hold the outputs of the earlier runs of this program (the same chains; later runs only add checks), `meta_tests/` the login-node metadata-only tests |

To rerun: `cd` here, move `inventory.json`, `inventory.md` and `figure_audit.md` into `logs/` (the job refuses
to overwrite them), then `sbatch run_inventory.sbatch`. `python make_inventory.py --meta` (login node)
skips the prefix hashing and writes `*_meta` files.

## Main results

1. **The 20 primary chains** (4 scenarios x Baseline/Limber/noRSD/HMCode/Limber+noRSD+HMCode) have all
   converged: `.checkpoint` says `converged: true`, final R-1 is between 0.030 and 0.049 (stopping rule
   R-1 < 0.05, R-1_cl < 0.2), and the number of rows equals the last `.progress` N for all of them.
   Every local copy under `plots/` is byte-identical to its original (sha256 from SOURCES; the size and mtime of all 897
   SOURCES entries were re-checked here and have not changed).
   - Roman-Real: Baseline in cocoa_approx (`amd`), the four approximations in cocoa_caslake (`kicp`/`caslake`), Dec 2025 - Feb 2026.
   - Rubin-Real: all five in cocoa_caslake, Jan - Feb 2026.
   - Roman-Harmonic: cocoa_approx, May 2026.
   - Rubin-Harmonic: cocoa_caslake, May 2026.
2. **Figures 7 and 8** (L599, L610, Omega_m-S8 contours) and **all chain-based numbers**
   (Table II bias rows, L620 baseline vs fiducial, L636 FoM, the L622-631 text) are made from the
   20 primary chains: **OK**.
   - The PDFs in `pic/` are sha256-identical to the files in `contours_{roman,lsst}_real_fourier_lcdm/`.
   - Those notebooks read `data/{real,fourier}/*` copies, which are byte-identical to the primary chains.
   - The figure files are newer than the copies.
   - The numbers are printed by `contours_{roman_real,roman_fourier,lsst_real,lsst_fourier}_lcdm/plot.ipynb` cell 2 (bias) and
     `contours_*_real_fourier_lcdm/plot.ipynb` cell 3 (FoM). All 24 numbers were recomputed independently from the
     primary chains in `../bias_coverage_all_lcdm`.
   - The bias values use the outdated Mahalanobis r, not the coverage-calibrated n (see that folder).
3. **Fig. analysis_choice_FoM (L761): WRONG CHAINS.** Four of its six chains are snapshots copied on
   2026-02-02, before those runs finished.
   - The snapshot chains: LSST x DES-like (this is the paper's Roman-Real baseline), LES x DES-like, LSST x SRD-like, LES x SRD-like.
   - Each copied `N.txt` is a byte prefix of the final original file.
   - Each copy's own `.checkpoint` says `converged: false`, with R-1 = 0.038, 0.071, 0.064 and 0.055 (three of them above the paper's 0.05 rule).
   - The copies hold 99%, 87%, 87% and 94% of the final rows.
   - The runs then finished on 2026-02-03/04, after the stopping rule in the yaml was relaxed from
     `Rminus1_stop: 0.015, Rminus1_cl_stop: 0.17` (still in the copies' `input.yaml`) to `0.05, 0.2`.
   - The two E21 chains are byte-identical to their converged originals.
   - The appendix text at L757 is qualitative and read off this figure.
   - Proposed fix (not done): copy the four final chain folders into `analysis_choice/data/` (keep the snapshots in a
     subfolder, say `data/snapshot_20260202/`), rerun `analysis_choice/plot.ipynb` cells 2 and 4, and replace
     `pic/analysis_choice_FoM.pdf`.
4. **Rubin-Harmonic Baseline: the mask file changed while the chain was running.**
   - The chain ran as job 49448147 (from 2026-05-09 23:37), then 49523145 (from 2026-05-12 12:45, cancelled 2026-05-13 13:03), then 49577762 (2026-05-13 13:04 - 23:44).
   - `cocoa_caslake/.../lsst_fourier/data/lsst_Y3.mask` has mtime 2026-05-13 10:44:58. Its content differs from the
     project repo's committed version (2026-03-20), which equals `data/lsst_Y3_legacy.mask`.
   - The old mask keeps 652 of 1500 points; the new one keeps 919 (267 points added, none removed).
   - CosmoLike reads the mask once, when a job starts. If the mask really changed at 10:44, then 217031 of the 321876
     rows (67.4%, the rows written before the 13:04 resume; exact split below) were sampled with the 652-point mask and
     the rest with the 919-point mask.
   - The four Rubin-Harmonic approximation chains all started after 10:44, so they used the current mask throughout.
   - The mtime proves only that the file was written at 10:44, not that its content changed then. It is also possible that
     the mask was changed earlier and only re-saved at 10:44.
   - The CosmoLike core folder of cocoa_caslake was replaced at 13:00 the same day (see 6). Whether the interface .so
     was rebuilt before the 13:04 resume is not recorded.
   - The git index of the lsst_fourier project repo records the committed `lsst_Y3.mask` as the file (inode) that is now
     `lsst_Y3_legacy.mask`, unmodified since 2026-02-11. So the committed file was renamed and a new file written. When
     the rename happened is not recorded. The mask notebook `generate_mask_4_DES_or_SRD.ipynb` (saved 10:47, content
     equal to the committed version: baryon budget 0.05, gammat 6 / wtheta 8 Mpc/h) writes `lsst_Y3.mask`. Its inputs
     are the May covariance and data vectors, which most plausibly explains the new cut.
   - Split test (`mask_split_check.txt`, job 65181669). The resume log's "Loaded n sample points" lines give the exact
     per-file boundary: A = rows written before 13:04 (217031), B = rows written after (104845). Result: B is not
     tighter than A. The FoM(Om,S8) is 117534 for A (after the 20% burn-in of each full file) and 103746 for B. The
     mean shift is negligible (n = 0.007). The halves of each segment differ by more than that: A 128102 vs 108955,
     B 89059 vs 128086. A FoM change smaller than about 30% cannot be detected this way. A had R-1 = 0.20 at the resume.
   - The published Rubin-Harmonic biases barely depend on which part is used as the baseline. Limber, noRSD, HMCode20
     and all three combined give 1.461 / 1.812 / 0.735 / 2.669 with the full chain, 1.484 / 1.840 / 0.748 / 2.709 with A,
     and 1.429 / 1.775 / 0.720 / 2.616 with B; |delta n| <= 0.05. The FoM changes of the approximations depend on the
     part used: +3% to +10% against A, +17% to +25% against B, +9% to +17% against the full chain. All of these are
     within the baseline's per-file spread (0.18-0.29).
   - Not decided: whether the mask on disk before 10:44 was the 652-point or the 919-point version. The split test is
     consistent with both: either the mask did not change at the resume, or the 267 added points (ss +5, gs +220,
     gg +42) add little (Om, S8) information. A decisive re-evaluation check is proposed in `mask_split_check.txt`
     section e (not run).
5. **Other figures** contain no MCMC chains (n(z), data-vector comparisons, code comparison).
   - `chi2_over_cosmology` reads the points of a 10000-point cobaya *evaluate* run (`Code-comparison/cocoa/.../roman_setup4_multievaluate`). Its copies are byte-identical.
   - It plots column 14 of `chis.txt`, which is the masked 3x2pt Delta chi2 (`ccl_compare_setup4_multievaluate.py` L209-230). The 17-name header line in `chis.txt` is stale: the rows have 15 columns.
   - `pic/3x2pt_dv_comparison_roman_fourier.pdf` differs from the plots/ file only in its PDF `/CreationDate`.
6. **Code state at run time**: see the "Git state at run time" table in `inventory.md`.
   - Install repos: every run that started before 2026-03-13 (all Dec 2025 - Feb 2026 chains), and every cocoa_caslake
     run of any date, ran at `ecab624d` (upstream CosmoLike/cocoa "Update", 2025-10-09). The cocoa_caslake HEAD never
     moved. The cocoa_approx clone was moved to `cf50828d` ("Backup", 2026-03-13), which is the HEAD for its May 2026 runs.
   - Project repos (`git init` / first commit in brackets): the cocoa_approx `roman_real` (2026-03-20) and
     `roman_fourier` (2026-03-20) repos and the cocoa_caslake `lsst_real` / `lsst_fourier` repos (2026-03-20) did not exist
     when the Feb chains ran, so those runs have no project commit.
   - The cocoa_caslake `roman_real` project is an upstream clone at `a333e38`.
   - The May reruns ran at `adbc041` (cocoa_approx roman_fourier) and `d1a7ae5` (cocoa_caslake lsst_fourier), plus uncommitted edits.
   - CosmoLike core: gitignored in both installs, so it is not in any install commit.
     - cocoa_approx: the core used before 2026-05-13 no longer exists and cannot be recovered.
     - cocoa_caslake: the Feb runs probably used the folder now called `cosmolike_core_legacy` (git `5df93dc` plus 14
       modified files; 13 have mtime 2026-02-11 15:59, cosmo2D.c 2026-02-24 12:29). This is inferred from folder
       dates, so confidence is medium; for runs that ended before 2026-02-11 the current edits postdate the run.
     - In both installs the core folder was replaced on 2026-05-13 while four May chains were running (Roman-Harmonic Limber, noRSD and
       HMCode; Rubin-Harmonic Baseline). Each had a resume job that started after the replacement.
   - No interface library that produced an MCMC chain survives. The `.so` files of cocoa_approx roman_real and
     roman_fourier are dated 2026-10-12, those of cocoa_caslake lsst_real and lsst_fourier 2026-10-01, and
     cocoa_caslake roman_real has no `.so` now. The Code-comparison/cocoa library (2026-04-23) predates its
     non-MCMC evaluate run (2026-04-30).
   - **Uncommitted changes present at run time cannot be recovered**. What is dirty now is listed per chain.
7. **Run history caveats.**
   - Roman-Real Limber and HMCode log to a fixed file name, so only the last (resume) job's log survives and the true
     start is not recorded; their first `.progress` entry is 2026-01-27.
   - No sbatch log survives for the 10 legacy harmonic chains; their dates come from `.progress`.
   - Rubin-Real Baseline: its `.progress` restarts at N = 311282 on 2026-01-27, mid-job, but the chain files keep every row since the -f start on 2026-01-20.
8. **Superseded harmonic versions.** The legacy (Feb 2026) and the May 2026 harmonic chains use different
   likelihood interfaces.
   - Legacy: `adopt_limber_gg`.
   - May: `adopt_nolimber_gg`, `lmax_nolimber: 150`, `implement_bin_average: 1`.
   - The May runs also used a regenerated data vector, covariance and mask. These files were modified 2026-05-04 to
     05-08, before the May runs started; the exception is the Rubin-Harmonic mask, rewritten 2026-05-13 (point 4).
   - The data vectors and covariances of the Feb runs survive as `*_legacy` files. For the masks, cocoa_caslake
     `lsst_Y3_legacy.mask` equals the committed version (2026-03-20). cocoa_approx roman_fourier has no `*_legacy`
     mask, and its current mask differs from the committed version.
   - Only `FoM_all_lcdm`, `contours_all_lcdm` and the `legacy/` subfolders read the legacy chains. None of them feeds the paper.

## How each field was obtained

| field | source | confidence |
|---|---|---|
| copies and byte identity | `../bias_coverage_all_lcdm/data/SOURCES` (job 65052860, verified in job 65106893); `data/HASHES_extra` + a sha256 prefix test for the analysis-choice copies | exact |
| install of a chain | path of the original; for the E21 chains, which exist byte-identically in both installs, the install whose sbatch log covers the run (the cocoa_approx folders are later copies, dated 2026-04-02) | high |
| run start / end | start = the last `-f` or new-start sbatch job that began before the first `.progress` entry; end = the last `.progress` entry. Jobs are assigned to a chain folder version by time; partition, node and state come from `sacct`; CPU type from the node's `sinfo` features (the logs do not print it) | high where the start job's log survives; marked "start not recorded" otherwise |
| git HEAD at run start | `git reflog --date=iso` of the install repo and of the nested project repo: the last HEAD entry before the start; a HEAD move during the run is listed | high when the reflog reaches back to the clone or initial commit (all repos here), with one caveat: git gc can expire entries for commits that are no longer reachable |
| CosmoLike core | folder dates in `external_modules/code/` and the git state of `cosmolike_core_legacy` | medium at best; none for cocoa_approx before 2026-05-13 |
| convergence | `.checkpoint`, `.progress`, row counts (from bias_coverage results.json, or `data/HASHES_extra`) | exact |
| scenario switches, data file | `input.yaml` / `updated.yaml` of the chain; the `.dataset` and every file it names are hashed now, their mtime is compared with the run dates, and with the project repo's committed version and any `*_legacy` copy | content at run time only when unchanged since, or matched |

## Validation (job 65180947, see `logs/run_inventory_65180947.out`)

20 primary chains, all converged, rows = N; SOURCES size/mtime unchanged (897 rows); 11 uncommented
`\includegraphics` in main.tex, all 11 audited; paper at 491e77d and unchanged during the job; no file
in the input chain folders changed during the job; error scan clean; `RESULT: OK`.

## Not covered

- The Fisher table (Table IV, L725-744) is not chain-based and was not traced.
- Whether the Rubin-Harmonic mask changed at the 13:04 resume is not decided (point 4; the split test is not decisive). The proposed re-evaluation check has not been run.
- The CPU of each job is not logged in the job output; it is inferred from the node's current Slurm features.
- `git status` (used to count dirty files) refreshes `.git/index` in the repos it inspects. That changes no tracked or working-tree content.
