# Block in the jaws, 18 Nov: measured offset in place of the assumed lidar bias (protocol, before the option and any run with it)

Measurement and scripts: `records/analysis_2026-11-18/attribution/in_hand/`. 18 Nov only, 12 grasps, 4 walls.

**Measured.** The attitude of the pendulum link to gravity (its own IMU) needs one jaw-fixed offset per grasp: 24 poses to 0.9 mrad (centred
blocks 8.6, an effect fixed to the crane 9.7). Long side of the block: mean -13.5 mm, sd between walls 22.6, within a wall 13.6. Closing direction: mean
6.2, sd 2.6. Lidar reading less this offset, first in-air pass, tangential, one day: 10.9 mm on the field slots; the simulation without any added bias has 14.6. So nothing is
left for a bias per grasp. It is an equivalent offset: mass and geometry are taken as equal (raw scans: slope 0.9 [0.5, 1.1] on it, no absolute check).
The two parts between and within walls rest on 4 walls, one of which (store) carries most of it.

**Option** `--in-hand-offset FILE` (`in_hand_1118.json`): per wall and per grasp a normal draw, m in the mount frame (x long side), moving the block's geometry
and mass together; `bias_sd` (radial, tangential) replaces `sequence.IN_HAND_SD`. Off by default. The planner keeps the centred load. Draws
depend on plan and seed (15 independent walls). No per-slot field value; nothing set from a test-2 term.

**Run.** Cell O: candidate v2 flags + the option, three plans, seeds 20-24, against N (candidate v2, same seeds). One value, one run. If a store
slot has fewer than 4 pairs, store seeds 25-39 are added for both cells, and all numbers are read from the extended set.
Statistics: field slots only, pairs by plan, slot and seed, slot mean squares averaged over the slots, 95 % over seeds (one draw for all plans); pair counts per slot;
every result also without the store top block.

**Known before** (setdown_drift, same seeds): N; I, no bias with centred blocks: touchdown 28.9 -> 18.3 along, 24.1 -> 13.8 across, final error 63 -> 56 mm;
C, mass offset per slot. The in-hand scatter comes from the same measurement and is no independent check.

**Predictions**, O against N:
1. lateral hang at the start of the lowering: store +2 to +10 mrad, d45 and rot90 -10 to +3; sd within a slot from 6.6 to 8-14 mrad (field over its 8 slots 8.7).
   The overall mean stays 5 mrad or more further out of the plane than the crane's: the crane's tilt joint reads 3-9 mrad more than its tool leans, not modelled.
2. slew error at first contact, store: mean change -6 to 0 mrad; d45 and rot90 within +-4.
3. touchdown along: 15 to 23 mm (field 17.4). Across: 12 to 18 mm, below the field (25.6).
4. in-hand reading, first in-air pass, tangential sd within a seed: 17 to 27 mm (field 25.5).
5. final error: falls by 0 to 12 mm.

**Accept** if all hold:
a. prediction 1 for store and for the scatter, prediction 4;
b. touchdown along falls, interval of the change below 0;
c. slew part of the drift and total drift along: the change is not above +3 mm, with and without the store top block;
d. no test-2 term that is inside in N is outside in O, except terms whose median moves toward the field value;
e. final error does not rise by more than 5 mm; settle timeouts at most 2 more than N, complete walls at most 2 fewer.

Otherwise not accepted; the option stays off. By prediction 3 rule d is the one most at risk: without the bias something else must make the scatter across the wall.

## Result (43f19aa, cell O against N, field slots, bootstrap over seeds)

Not accepted; `--in-hand-offset` stays off. Store top had no pair in seeds 20-24, so store seeds 25-39 were added (pairs per slot 4-18, top 7).
- Met: store hang +5.3 [+2.8, +7.6] mrad; in-hand reading 17.5 mm; touchdown along 29.3 -> 22.1, -7.2 [-12.2, -1.9]; slew part -1.6 [-4.9, +1.6].
- Missed: sd of the hang within a slot 7.6 (8-14); drift along 37.8 -> 60.2; two test-2 terms pushed out (touchdown across 13.8, in-air hang along);
  final error +6.1 [-4.7, +17.2] mm (limit +5); 28 settle timeouts.
- The drift and the timeouts come from the first store block: in 11 of 20 walls a settle wait runs out (in 8 the tip still swings by 0.13-0.87 rad before the entry) and the arm swings with it. Without
  those walls (post hoc, no verdict) the drift is 41.4 -> 39.5 and touchdown across is still too small.
