#!/bin/bash
# Roman-Real mixes installs: the baseline chain is from cocoa_approx, the four approximation chains from
# cocoa_caslake. This read-only check shows whether both fitted the same likelihood inputs and code.
# Output: install_check_roman_real.txt (next to this script). Light (hashes a few files, git queries).
# Usage: bash check_roman_real_installs.sh
set -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUTF=$HERE/install_check_roman_real.txt
A=/project/chihway/junzhou/cocoa_approx/Cocoa
C=/project/chihway/junzhou/cocoa_caslake/Cocoa
CP=$HERE/../contours_roman_real_lcdm/data
{
echo "# check_roman_real_installs.sh  $(date '+%F %T %Z')  host $(hostname)"
echo
echo "## 1. Chain configs (local copies, byte-identical to the originals; see data/SOURCES)"
echo "baseline = cocoa_approx/projects/roman_real/chains/roman_lcdm_baseline_mcmc (Dec 12 2025 - Feb 3 2026)"
echo "approximations = cocoa_caslake/projects/roman_real/chains/roman_lcdm_*_mcmc (Feb 3 - Feb 26 2026)"
for c in limber noRSD hmcode20 limber_noRSD_hmcode20; do
  echo "--- updated.yaml baseline vs $c:"
  diff $CP/roman_lcdm_baseline_mcmc/updated.yaml $CP/roman_lcdm_${c}_mcmc/updated.yaml | grep '^[<>]'
done
echo "(cobaya / CAMB versions in updated.yaml:)"; grep -n "version:" $CP/roman_lcdm_baseline_mcmc/updated.yaml $CP/roman_lcdm_limber_mcmc/updated.yaml | grep -v null
echo
echo "## 2. Likelihood inputs: data/roman_mcmc.dataset and the files it names (sha256[:16] | size | mtime | git HEAD sha256[:16])"
for f in roman_mcmc.dataset roman_baseline.modelvector roman_baseline.modelvector_legacy cov_roman roman_Y3.mask lsst_lens_4cosmolike.nz fiducial.nz; do
  for I in A C; do
    eval P=\$$I/projects/roman_real
    name=$([ $I = A ] && echo cocoa_approx || echo cocoa_caslake)
    if [ -f $P/data/$f ]; then
      g=$(git -C $P ls-files --error-unmatch data/$f >/dev/null 2>&1 && (git -C $P show HEAD:data/$f | sha256sum | cut -c1-16) || echo untracked)
      echo "$f | $name | $(sha256sum < $P/data/$f | cut -c1-16) | $(stat -c %s $P/data/$f) | $(stat -c %y $P/data/$f | cut -c1-19) | HEAD $g"
    else
      echo "$f | $name | MISSING"
    fi
  done
done
echo "dataset contents (identical in both installs if the sha256 above agree):"; sed 's/^/   /' $A/projects/roman_real/data/roman_mcmc.dataset; echo
echo
echo "## 3. roman_real project repos"
for P in $A/projects/roman_real $C/projects/roman_real; do
  echo "$P: origin $(git -C $P remote get-url origin) branch $(git -C $P rev-parse --abbrev-ref HEAD) HEAD $(git -C $P rev-parse HEAD) ($(git -C $P log -1 --format=%ad --date=short)) tracked-modified $(git -C $P status --porcelain --untracked-files=no | wc -l)"
done
echo
echo "## 4. Likelihood / interface source: cocoa_approx git HEAD (34e8332, 2026-03-20 'initial commit'; the approx working"
echo "##    tree was edited 2026-05-06, after the Feb chains) vs cocoa_caslake working tree (mtimes Dec 2025, before its Feb chains)"
for f in interface/interface.cpp interface/MakefileCosmolike interface/cosmolike_roman_real_interface.py \
         likelihood/_cosmolike_prototype_base.py likelihood/combo_3x2pt.py likelihood/combo_3x2pt.yaml \
         likelihood/params_lens.yaml likelihood/params_source.yaml; do
  a=$(git -C $A/projects/roman_real show HEAD:$f 2>/dev/null | sha256sum | cut -c1-16)
  aw=$(sha256sum < $A/projects/roman_real/$f | cut -c1-16)
  c=$(sha256sum < $C/projects/roman_real/$f | cut -c1-16)
  echo "$f | approx HEAD $a | approx worktree $aw | caslake worktree $c ($(stat -c %y $C/projects/roman_real/$f | cut -c1-10)) | $([ $a = $c ] && echo 'HEAD == caslake' || echo DIFFERENT)"
done
echo "--- diff approx HEAD:interface/interface.cpp vs caslake interface/interface.cpp:"
git -C $A/projects/roman_real show HEAD:interface/interface.cpp | diff - $C/projects/roman_real/interface/interface.cpp
echo
echo "## 5. CosmoLike core (external_modules/code/cosmolike, compiled into the interface)"
for I in $A $C; do
  K=$I/external_modules/code
  echo "$K/cosmolike -> $(readlink -f $K/cosmolike) (symlink made $(stat -c %y $K/cosmolike | cut -c1-10)); cosmo2D.c mtime $(stat -c %y $K/cosmolike/cosmo2D.c | cut -c1-19)"
done
ls -ld --time-style=+%F $C/external_modules/code/cosmolike_core_legacy | awk '{print "caslake also has cosmolike_core_legacy, dir mtime", $6}'
echo "caslake cosmolike_core_legacy git: HEAD $(git -C $C/external_modules/code/cosmolike_core_legacy rev-parse --short HEAD) modified: $(git -C $C/external_modules/code/cosmolike_core_legacy status --porcelain --untracked-files=no | tr '\n' ' ') cosmo2D.c mtime $(stat -c %y $C/external_modules/code/cosmolike_core_legacy/cosmolike/cosmo2D.c | cut -c1-19)"
echo "current cores identical between installs?"
for f in cosmo2D.c cosmo3D.c IA.c redshift_spline.c radial_weights.c bias.c basics.c halo.c baryons.c structs.c pt_cfastpt.c generic_interface.cpp generic_interface.hpp; do
  echo "   $f $(cmp -s $A/external_modules/code/cosmolike/$f $C/external_modules/code/cosmolike/$f && echo same || echo DIFFERENT)"
done
echo "interface binaries: approx $(ls -l --time-style=+%F $A/projects/roman_real/interface/*.so 2>/dev/null | awk '{print $6, $7}'); caslake .so: $(ls $C/projects/roman_real/interface/*.so 2>/dev/null || echo none) (objects dated $(stat -c %y $C/projects/roman_real/interface/cosmo2D.o | cut -c1-10))"
} > $OUTF 2>&1
echo "wrote $OUTF"
