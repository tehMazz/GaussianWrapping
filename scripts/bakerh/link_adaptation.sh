#!/usr/bin/env bash
# Re-create the three adaptation/ symlinks inside the submodules, and apply the VoxHammer upstream patch.
# Run this once after `git clone --recursive`, before any completion / editing / baseline work.
#
# WHY: our wrappers for object completion, object editing and the two baselines live in THIS repo, under
# adaptation/{voxhammer,omni3dedit,editsplat}/. The scripts inside them expect to be reached as
# <Submodule>/adaptation/..., because they find this repo by going two directories up from their own file
# (VoxHammer/adaptation/complete_object.py:57-59). A symlink gives them that path without duplicating the code.
# Those symlinks live inside the submodules, so git cannot carry them: a fresh clone checks out the upstream
# submodule and nothing else. Hence this script. It is idempotent and never overwrites a real directory.
#
# Usage (from the repo root):
#   bash scripts/bakerh/link_adaptation.sh          # create the links + apply the patch
#   bash scripts/bakerh/link_adaptation.sh --check  # report only, change nothing (exit 1 if something is missing)
#
# NOT handled here (gitignored, ~350 MB, only needed for completion / editing, not for training or removal):
#   adaptation/voxhammer/third_party/{bpy-renderer,mip-splatting,nvdiffrast,utils3d}
#   adaptation/editsplat/third_party/{GroundingDINO,diff-gaussian-rasterization-k0}
# Clone those from upstream into those paths when you get to the completion / editing arms.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
CHECK=0; [ "${1:-}" != --check ] || CHECK=1
rc=0

echo "repo: $ROOT"
echo

for pair in 'VoxHammer:voxhammer' 'Omni3DEdit:omni3dedit' 'EditSplat:editsplat'; do
  sub=${pair%%:*}; dst=${pair##*:}
  want="../adaptation/$dst"
  link="$sub/adaptation"
  if [ ! -d "$sub" ]; then
    echo "  $link: submodule $sub is not checked out -> git submodule update --init --recursive $sub"
    rc=1; continue
  fi
  if [ ! -d "adaptation/$dst" ]; then
    echo "  $link: adaptation/$dst is missing from this repo (bad clone?)"
    rc=1; continue
  fi
  if [ -L "$link" ]; then
    have=$(readlink "$link")
    if [ "$have" = "$want" ]; then
      echo "  $link -> $have   ok"
    else
      echo "  $link -> $have   WRONG TARGET (want $want)"
      if [ "$CHECK" -eq 0 ]; then ln -sfn "$want" "$link" && echo "    relinked to $want"; else rc=1; fi
    fi
  elif [ -e "$link" ]; then
    echo "  $link: a real file or directory is already there; left untouched."
    echo "    If it holds your own edits, merge them into adaptation/$dst and then replace it with the symlink."
    rc=1
  else
    if [ "$CHECK" -eq 0 ]; then
      ln -s "$want" "$link" && echo "  $link -> $want   created"
    else
      echo "  $link: MISSING (run without --check to create it)"; rc=1
    fi
  fi
done

echo
# The torch.isin whole-row fix (upstream VoxHammer issues #8 / #15). Without it the editable region inflates and
# VoxHammer edits silently regress, so this is applied, not optional.
patch=adaptation/voxhammer/patches/isin_rowmatch.patch
target=voxhammer/edit_pipeline.py
if [ ! -f "$patch" ]; then
  echo "  $patch: missing from this repo"; rc=1
elif [ ! -d VoxHammer ]; then
  echo "  VoxHammer patch: submodule not checked out"; rc=1
elif ! git -C VoxHammer rev-parse --git-dir > /dev/null 2>&1; then
  echo "  VoxHammer patch: VoxHammer/ is not a git checkout -> git submodule update --init --recursive VoxHammer"
  rc=1
elif [ ! -f "VoxHammer/$target" ]; then
  echo "  VoxHammer patch: VoxHammer/$target does not exist (submodule checked out empty?)"; rc=1
elif git -C VoxHammer apply --check --reverse "$ROOT/$patch" > /dev/null 2>&1; then
  echo "  VoxHammer $target: patch already applied   ok"
elif git -C VoxHammer apply --check "$ROOT/$patch" > /dev/null 2>&1; then
  if [ "$CHECK" -eq 0 ]; then
    git -C VoxHammer apply "$ROOT/$patch" && echo "  VoxHammer $target: patch applied"
  else
    echo "  VoxHammer $target: patch NOT applied (run without --check to apply it)"; rc=1
  fi
else
  echo "  VoxHammer $target: the patch neither applies nor is applied - the submodule is at an unexpected commit."
  echo "    Expected $(git -C VoxHammer rev-parse --short HEAD 2>/dev/null) to match the recorded gitlink;"
  echo "    see adaptation/voxhammer/README.md for the manual edit."
  rc=1
fi

echo
[ "$rc" -eq 0 ] && echo "adaptation links: OK" || echo "adaptation links: SOMETHING IS MISSING (see above)"
exit $rc
