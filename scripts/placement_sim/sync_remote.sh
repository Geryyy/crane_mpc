#!/bin/bash
# sync_remote.sh: write REV, then rsync placement_sim to the cds-ebc copy. REV: placement_sim's git
# describe; each repo the copy uses but this does not sync: the commit whose tracked files it holds
# unchanged, else unsynced
set -eu
H=geraldebmer@100.101.15.36; D=cbs_study/r363; W=$D/ws/src/concrete_block_stack
S=$(cd "$(dirname "$0")/../../.." && pwd); E="ssh -o BatchMode=yes"; T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
{ echo "placement_sim $(git -C "$S/crane_mpc" describe --always --dirty)"
  for r in crane_mpc crane_model crane_ocp crane_planning concrete_block_motion_planning \
           concrete_block_assembly_planning; do
    h=$(git -C "$S/$r" rev-parse --short HEAD); mkdir "$T/$r"
    git -C "$S/$r" archive HEAD | tar -x -C "$T/$r"; rm -rf "$T/$r/scripts/placement_sim"
    d=$(rsync -nrcm --exclude '*.btlog' --out-format=%n -e "$E" "$T/$r/" "$H:$W/$r/")
    [ -z "$d" ] || h=unsynced
    echo "$r $h"; done; } > "$T/REV"
cat "$T/REV"
rsync -e "$E" "$T/REV" "$H:$D/REV"
rsync -rt --exclude __pycache__ -e "$E" "$S/crane_mpc/scripts/placement_sim/" \
  "$H:$W/crane_mpc/scripts/placement_sim/"
