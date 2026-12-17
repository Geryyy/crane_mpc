#!/bin/bash
# sync_remote.sh [TREE]: rsync placement_sim to the cds-ebc copy ~/cbs_study/TREE (r363), then write
# TREE/REV. REV: placement_sim's git describe; each repo the copy uses but this does not sync: the
# commit whose tracked files it holds unchanged (HEAD or the one the last REV named), else unsynced
set -eu
H=geraldebmer@100.101.15.36; D=cbs_study/${1:-r363}; W=$D/ws/src/concrete_block_stack
S=$(cd "$(dirname "$0")/../../.." && pwd); E="ssh -o BatchMode=yes"; T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
$E "${H}" "cat $D/REV 2>/dev/null" > "$T/old" || true
{ echo "placement_sim $(git -C "$S/crane_mpc" describe --always --dirty)"
  for r in crane_mpc crane_model crane_ocp crane_planning concrete_block_motion_planning \
           concrete_block_assembly_planning; do
    h=unsynced
    old=$(awk -v r=$r '$1 == r {print $2}' "$T/old")
    for c in $(git -C "$S/$r" rev-parse --short HEAD) $old; do
      [ "$c" = unsynced ] && continue
      rm -rf "$T/$r"; mkdir "$T/$r"
      git -C "$S/$r" archive "$c" | tar -x -C "$T/$r"; rm -rf "$T/$r/scripts/placement_sim"
      d=$(rsync -nrcm --exclude '*.btlog' --out-format=%n -e "$E" "$T/$r/" "$H:$W/$r/")
      [ -z "$d" ] && { h=$c; break; }
    done
    echo "$r $h"; done; } > "$T/REV"
cat "$T/REV"
$E "$H" "rm -f $D/REV"  # no stamp while the code is in flight
rsync -rt --exclude __pycache__ -e "$E" "$S/crane_mpc/scripts/placement_sim/" \
  "$H:$W/crane_mpc/scripts/placement_sim/"
rsync -e "$E" "$T/REV" "$H:$D/REV.tmp" && $E "$H" "mv $D/REV.tmp $D/REV"
