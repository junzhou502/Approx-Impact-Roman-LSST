#!/bin/bash
#SBATCH --job-name=analysis_choice_final
#SBATCH --output=logs/run_final_chains_%j.out
#SBATCH --error=logs/run_final_chains_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
#SBATCH --no-requeue
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task analysis-choice-final-chains-20261216: rebuild the paper's analysis-choice FoM figure (main.tex L761)
# from the final chains instead of the 2026-02-02 snapshots. Submit from this folder:
#   cd <folder> && sbatch run_final_chains.sbatch
# Structure copied from ../paper_chain_inventory/run_mask_split_check.sbatch (provenance, refusal, error scan).
# Steps: keep the old figure (pic/*_snapshot.*), copy_final_chains.py (move snapshots, copy finals, SOURCES),
# rerun_FoM.py snapshot (reproduction check), rerun_FoM.py final (new figure + notebook outputs), rerun_FoM.py compare.
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/rerun_FoM.py ] && [ -f $OUT/copy_final_chains.py ] && [ -f $OUT/plot.ipynb ] || { echo "RESULT: FAILED submit from plots/analysis_choice"; exit 1; }
cd $OUT
mkdir -p logs
J=$SLURM_JOB_ID
JZ=/project/chihway/junzhou
CONDA=$JZ/miniconda3
PAPER=$JZ/paper-accurate-modeling

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo)"
echo "job:      $J"
for r in $JZ/plots $PAPER $JZ/cocoa_approx $JZ/cocoa_approx/Cocoa/projects/roman_real $JZ/cocoa_caslake $JZ/cocoa_caslake/Cocoa/projects/roman_real; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain --untracked-files=no | wc -l) (tracked files only)"
done
quota 2>/dev/null | grep -E 'chihway' | head -2

for f in pic/analysis_choice_FoM_snapshot.pdf pic/analysis_choice_FoM_snapshot.png data/_snapshots_20261216 data/SOURCES \
         FoM_snapshot_vs_final.txt FoM_snapshot_vs_final.json; do
  [ -e $f ] && { echo "RESULT: FAILED $f exists (refusing to overwrite)"; exit 1; }
done

sha256sum $PAPER/main.tex $PAPER/pic/*.pdf > logs/paper_sha_before_$J.txt
ORIGS="$JZ/cocoa_approx/Cocoa/projects/roman_real/chains/roman_lcdm_baseline_mcmc $JZ/cocoa_approx/Cocoa/projects/roman_real/chains/roman_les_lcdm_baseline_mcmc \
       $JZ/cocoa_caslake/Cocoa/projects/roman_real/chains/roman_lcdm_SRDmask_mcmc $JZ/cocoa_approx/Cocoa/projects/roman_real/chains/roman_les_lcdm_SRDmask_mcmc \
       $JZ/cocoa_caslake/Cocoa/projects/roman_real/chains/roman_tim_lcdm_baseline_mcmc $JZ/cocoa_caslake/Cocoa/projects/roman_real/chains/roman_tim_SRDlike_lcdm_baseline_mcmc"
MARK=logs/.start_marker_$J
touch $MARK

# 1. keep the figure the paper uses now (pic/analysis_choice_FoM.pdf is modified vs the last commit, so git does not hold it)
cp pic/analysis_choice_FoM.pdf pic/analysis_choice_FoM_snapshot.pdf
pdftoppm -png -r 300 -singlefile pic/analysis_choice_FoM_snapshot.pdf pic/analysis_choice_FoM_snapshot
sha256sum pic/analysis_choice_FoM_snapshot.pdf $PAPER/pic/analysis_choice_FoM.pdf

source $CONDA/etc/profile.d/conda.sh
conda activate cocoa
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1

# 2. move snapshots, copy final chains, write data/SOURCES
python copy_final_chains.py > logs/copy_final_chains_$J.log 2>&1
RC1=$?
echo "copy_final_chains rc=$RC1"; cat logs/copy_final_chains_$J.log
grep -q 'COPY_RESULT: OK' logs/copy_final_chains_$J.log || { echo "RESULT: FAILED copy step"; exit 1; }

# 3-5. the notebook cells with the notebook's kernel (plot_dist), driven by nbclient from ml-3.11
conda activate ml-3.11
PY=$CONDA/envs/ml-3.11/bin/python
for m in snapshot final compare; do
  $PY rerun_FoM.py $m > logs/rerun_FoM_${m}_$J.log 2>&1
  echo "rerun_FoM $m rc=$?"
  tail -12 logs/rerun_FoM_${m}_$J.log
done

sha256sum $PAPER/main.tex $PAPER/pic/*.pdf > logs/paper_sha_after_$J.txt
cmp -s logs/paper_sha_before_$J.txt logs/paper_sha_after_$J.txt && PAPER_OK=1 || PAPER_OK=0
echo "paper unchanged: $PAPER_OK"
NEWER=$(find $ORIGS -newer $MARK 2>/dev/null | wc -l)
echo "files in the original chain folders modified during the job: $NEWER"
rm -f $MARK

ERRS=$(cat logs/copy_final_chains_$J.log logs/rerun_FoM_*_$J.log | grep -cE 'Traceback|Error|ERROR|LoggedError|Segmentation|Illegal instruction|RuntimeWarning|\bnan\b|\binf\b')
echo "error/nan lines in step logs: $ERRS"
grep -nE 'Traceback|Error|ERROR|LoggedError|\bnan\b|\binf\b' logs/copy_final_chains_$J.log logs/rerun_FoM_*_$J.log | head -10
OKS=0
grep -q 'RERUN_RESULT\[snapshot\]: OK' logs/rerun_FoM_snapshot_$J.log && OKS=$((OKS+1))
grep -q 'RERUN_RESULT\[final\]: OK' logs/rerun_FoM_final_$J.log && OKS=$((OKS+1))
grep -q 'COMPARE_RESULT: OK' logs/rerun_FoM_compare_$J.log && OKS=$((OKS+1))
echo "step results OK: $OKS/3"
echo "products:"
for f in pic/analysis_choice_FoM.pdf pic/analysis_choice_FoM.png pic/analysis_choice_FoM_snapshot.pdf pic/analysis_choice_FoM_snapshot.png \
         FoM_snapshot_vs_final.txt FoM_snapshot_vs_final.json data/SOURCES plot.ipynb logs/FoM_numbers_snapshot_$J.json logs/FoM_numbers_final_$J.json \
         copy_final_chains.py rerun_FoM.py run_final_chains.sbatch; do
  [ -s $f ] && sha256sum $f || echo "MISSING $f"
done
git -C $JZ/plots status --porcelain -- analysis_choice
if [ $RC1 -eq 0 ] && [ $OKS -eq 3 ] && [ $PAPER_OK -eq 1 ] && [ $NEWER -eq 0 ] && [ $ERRS -eq 0 ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED copy_rc=$RC1 steps_ok=$OKS/3 paper_ok=$PAPER_OK origs_newer=$NEWER error_lines=$ERRS"
fi
