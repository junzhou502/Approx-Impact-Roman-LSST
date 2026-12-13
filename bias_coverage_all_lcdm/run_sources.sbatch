#!/bin/bash
#SBATCH --job-name=bias_cov_sources
#SBATCH --output=logs/run_sources_%j.out
#SBATCH --error=logs/run_sources_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task bias-coverage-all-lcdm-20261212: write data/SOURCES (sha256 inventory of the local chain copies
# in the other plots/ folders and of their originals in the installs). Read-only on all inputs.
# Submit from this folder: cd <folder> && sbatch run_sources.sbatch
set -o pipefail
OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/make_sources.py ] || { echo "RESULT: FAILED submit from the folder containing make_sources.py"; exit 1; }
[ -e $OUT/data/SOURCES ] && { echo "RESULT: FAILED data/SOURCES exists (refusing to overwrite)"; exit 1; }
echo "date: $(date '+%F %T %Z')  host: $(hostname)  job: $SLURM_JOB_ID"
echo "cpu:  $(grep -m1 'model name' /proc/cpuinfo)"
J=/project/chihway/junzhou
for r in $J/plots $J/cocoa_approx $J/cocoa_approx/Cocoa/projects/roman_real $J/cocoa_approx/Cocoa/projects/roman_fourier \
         $J/cocoa_approx/Cocoa/projects/lsst_real $J/cocoa_caslake $J/cocoa_caslake/Cocoa/projects/roman_real \
         $J/cocoa_caslake/Cocoa/projects/lsst_real $J/cocoa_caslake/Cocoa/projects/lsst_fourier; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain | wc -l)"
done
source $J/miniconda3/etc/profile.d/conda.sh
conda activate cocoa
export PYTHONDONTWRITEBYTECODE=1
python $OUT/make_sources.py 2>&1 | tee $OUT/logs/make_sources_$SLURM_JOB_ID.log
rc=${PIPESTATUS[0]}
grep -nE 'ERROR|Error|Traceback' $OUT/logs/make_sources_$SLURM_JOB_ID.log && scan=1 || scan=0
sha256sum $OUT/data/SOURCES
if [ $rc -eq 0 ] && [ $scan -eq 0 ] && [ -s $OUT/data/SOURCES ] && grep -q 'MAKE_SOURCES_RESULT: OK' $OUT/logs/make_sources_$SLURM_JOB_ID.log; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED rc=$rc scan=$scan"; exit 1
fi
