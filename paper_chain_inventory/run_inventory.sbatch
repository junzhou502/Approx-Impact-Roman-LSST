#!/bin/bash
#SBATCH --job-name=chain_inventory
#SBATCH --output=logs/run_inventory_%j.out
#SBATCH --error=logs/run_inventory_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task chain-inventory-paper-20261214. Submit from this folder:
#   cd <folder> && sbatch run_inventory.sbatch
# Adapted from ../bias_coverage_all_lcdm/run_plot.sbatch (same header, provenance and checks). Pure
# Python (yaml, hashlib, git, sacct): no CosmoLike .so and no getdist, so start_cocoa.sh is not used.
# Hashes ~4.5 GB (analysis-choice chain copies and their originals) into data/HASHES_extra.
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/make_inventory.py ] && [ -f $OUT/run_inventory.sbatch ] || { echo "RESULT: FAILED submit from the folder containing make_inventory.py"; exit 1; }
echo "outdir:   $OUT"
LOG=$OUT/logs
J=$SLURM_JOB_ID
JZ=/project/chihway/junzhou
CONDA=$JZ/miniconda3

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo)"
echo "job:      $J"
for r in $JZ/plots $JZ/paper-accurate-modeling $JZ/Code-comparison/cocoa $JZ/cocoa_approx \
         $JZ/cocoa_approx/Cocoa/projects/roman_real $JZ/cocoa_approx/Cocoa/projects/roman_fourier \
         $JZ/cocoa_caslake $JZ/cocoa_caslake/Cocoa/projects/roman_real $JZ/cocoa_caslake/Cocoa/projects/lsst_real \
         $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier $JZ/cocoa_caslake/Cocoa/external_modules/code/cosmolike_core_legacy; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain --untracked-files=no | wc -l) (tracked files only)"
done

# never overwrite: the products must not exist yet (data/HASHES_extra is reused if present)
for f in inventory.json inventory.md figure_audit.md; do
  [ -e $OUT/$f ] && { echo "RESULT: FAILED $f exists (refusing to overwrite; move it into logs/ first)"; exit 1; }
done

PAPER=$JZ/paper-accurate-modeling
sha256sum $PAPER/main.tex $PAPER/pic/*.pdf > $LOG/paper_sha_before_$J.txt
MARK=$LOG/.start_marker_$J
touch $MARK

source $CONDA/etc/profile.d/conda.sh
conda activate cocoa
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "python:   $(which python) $(python --version 2>&1)"

cd $OUT
python make_inventory.py > $LOG/make_inventory_$J.log 2>&1
RC=$?
echo "make_inventory rc=$RC"
tail -3 $LOG/make_inventory_$J.log

# nothing outside this folder may change: paper files, and the chain folders that were read
sha256sum $PAPER/main.tex $PAPER/pic/*.pdf > $LOG/paper_sha_after_$J.txt
cmp -s $LOG/paper_sha_before_$J.txt $LOG/paper_sha_after_$J.txt && PAPER_OK=1 || PAPER_OK=0
echo "paper unchanged: $PAPER_OK"
INPUTS="$JZ/plots/analysis_choice/data $JZ/plots/chi2_over_cosmology/data $JZ/cocoa_approx/Cocoa/projects/roman_real/chains \
        $JZ/cocoa_approx/Cocoa/projects/roman_fourier/chains $JZ/cocoa_caslake/Cocoa/projects/roman_real/chains \
        $JZ/cocoa_caslake/Cocoa/projects/lsst_real/chains $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier/chains \
        $JZ/Code-comparison/cocoa/Cocoa/projects/roman_real/chains/roman_setup4_multievaluate"
NEWER=$(find $INPUTS -newer $MARK 2>/dev/null | wc -l)
find $INPUTS -newer $MARK 2>/dev/null | head -20 > $LOG/inputs_newer_$J.txt
echo "files in input folders modified during the job: $NEWER (list: logs/inputs_newer_$J.txt; another job writing chains there would also show up)"
rm -f $MARK

ERRS=$(grep -cE 'Traceback|Error|ERROR|LoggedError|Segmentation|Illegal instruction' $LOG/make_inventory_$J.log)
echo "error lines in make_inventory log: $ERRS"
grep -q 'INVENTORY_RESULT: OK' $LOG/make_inventory_$J.log && INV=1 || INV=0
echo "products:"
for f in inventory.json inventory.md figure_audit.md data/HASHES_extra make_inventory.py run_inventory.sbatch; do
  [ -s $OUT/$f ] && sha256sum $OUT/$f || echo "MISSING $f"
done
if [ $RC -eq 0 ] && [ $INV -eq 1 ] && [ $PAPER_OK -eq 1 ] && [ $ERRS -eq 0 ] && [ -s $OUT/inventory.json ] && [ -s $OUT/data/HASHES_extra ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED rc=$RC inventory_ok=$INV paper_ok=$PAPER_OK error_lines=$ERRS"
fi
