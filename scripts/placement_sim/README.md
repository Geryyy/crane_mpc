# Placement sim — issue 363

Step 0: replay recorded 11-18 JTC commands open loop into MuJoCo + C3 and tune the plant to the crane.

    ./replay.py SEG.npz --act-map --act-delay --act-stick [--json OUT] [--plot] [--save]
    ./check_replay.py        # round trip with the layers off must be exact

Segments: `records/analysis_2026-11-18/replay/extract_replay.py` (bag host) -> `~/cbs_replay_1118/*.npz`
(24: transfer + place for the 12 placements). Tuning runs and tables: `~/cbs_replay_1118/{axis,actuation,passive}_fit/`.

- `actuation.py` — between u and C3: per-axis, per-direction map |u| -> delivered (11 speed bins),
  per-axis dead time, stiction (sticks below a release speed, breaks free on the signed integral of u
  since sticking: slew -q1 1.6 mrad, rotator +11.5 mrad, telescope retract 9.7 mm). Each element off
  unless given; the value scales it (`--act-stick 0.5` = half breakaway) for the improvement studies.
- `actuation.py --act-chain` — the physical chain instead: u -> Psi_1118 (`psi.py`, boom p_A from the
  segment) -> dead time -> measured H (sp -> velocity, `hydraulics_H/curve.csv` pooled) -> lag -> lost
  motion -> C3 (no Psi gain, no C3 dead time). Elements off unless given, value = scale:
  `--chain-floor` (boom lowering ~3.5 mrad/s at any opening), `--chain-band` (Coulomb band x oil
  compliance from `friction/`: slew 4.5/6.7 mrad, telescope 4.5 mm per start), `--chain-backlash`
  (rotator 10 mrad), `--chain-hyst S[,S-]` (spool edge hysteresis, falling vs rising, reset when
  sp changes sign; slew +1 / -7 sp x1e3 since v5c, measured on the 11-18 replays (gate v5c);
  v5/v5b 8 both ways from the `friction/ramp_edge` campaign ramps; was 4 and never on before v5).
  Study knobs: `--chain-psi-step S` (step = S x the simulated
  valve's edge, so step + deadband 0 = no step), `--chain-deadband S`, both `S` or per direction
  `S+,S-` (`1.25,1`: +q1 edge only), `--chain-compliance S`, `chain_gain`. Deadband > 1 stretches
  H below the edge and shifts it above (before v5 it also scaled the sub-edge flow up; never run).
  Run with `--act-chain --chain-floor --chain-band --chain-backlash`.
- `--chain-creep S`: empirical stand-in for the stroke creep below, cause not modelled. While the
  boom is commanded down (u_ha < 0) and |u_sw| < 2 mrad/s the slew gets a +theta1 velocity drawn
  once per actuator build (per placement in run_wall, seeded by `--seed`) from N(0.21, 0.21)
  mrad/s, x S. Measured as replay recorded - sim slew velocity over those samples, 8 training
  place segments (pre-stroke descents creep too); with the boom not lowering the sim slew runs
  ahead instead (-0.3 mrad/s, not modelled). Replay at the mean (sd 0): stroke slew deficit,
  median over 11 places, -2.5 -> +0.5 mrad; train |error at load-off| 4.3 -> 1.5 mrad, the 3
  held-out places 3.8 -> 8.8 (one outlier each way, n too small to tell). Held out: run1 c0_b2,
  run3 c0_b1, run5 c0_b0; run2 c1_b0 has no load-off. As-run since v3: all 12, N(0.30, 0.47);
  v5b refit with hysteresis 8, N(0.24, 0.51) (train 8: N(0.19, 0.25)); v5c with +1 / -7, N(0.29,
  0.47) (train 8: N(0.20, 0.22)). Hysteresis does not explain the creep: it acts at the end of slew
  moves, outside the creep's samples.
- `passive.py` — tip/tilt Coulomb friction 45 / 25 N m, payload com 0.95 m below K8, start at the
  model hang plus the recorded swing.

Held-out placements, median |sim - crane| at the end of the place sequence (baseline -> tuned):
slew 22 -> 8 mrad, boom 79 -> 7, arm 41 -> 8, telescope 81 -> 34 mm, rotator 62 -> 16 mrad; slew at
load-off -7.9 -> +1.1 mrad. Tilt period 2.84 vs 2.80 s, damping 0.17 vs 0.18.

Not matched yet: telescope at low speed (34 mm held out), rotator over transfers (~40 mrad), small tip
swings creep in the sim (3.6 vs 0.3 mrad). Tip encoder reads +26.7 mrad off the model hang, constant
over poses (zero offset or pin play, not separable from joint data).

## Calibration gate (step 7), v5c 2026-12-17: passed, 15 of 15 rows on 60 walls

    ./gate.py ~/cbs_replay_1118/gate/g5c/h1-7_o1_r05_t25_g15_k29_47_s*/wall*.csv  # runs: r363/cal5c.sh 0 10

As-run config (`study.py` WORLD + CHAIN + EMPIRICAL): v5b with the slew hysteresis per direction,
+1 / -7 sp (measured below), and the creep refit under it, N(0.29, 0.47) mrad/s. 3 plans x 20 seeds
in two blocks (seeds 0-9, 10-19), code 4bf7343. A block alone moves rows by up to 4 mm, so the gate
is judged on the 60 walls.

| term | sim along, 60 walls | s0 / s10 | field along | sim cross, 60 walls | s0 / s10 | field cross |
|---|---|---|---|---|---|---|
| b | 13.5 [12.4, 14.6] | 13.2 / 13.8 | 13.5 [9.3, 24.7] | 12.5 [11.4, 13.5] | 12.6 / 12.4 | 11.9 [8.2, 21.8] |
| c_short | 21.8 [19.2, 24.5] | 20.3 / 23.2 | 14.4 [9.9, 26.2] | 15.4 [12.2, 18.5] | 13.1 / 17.3 | 12.2 [8.4, 22.3] |
| c_hang | 12.8 [11.1, 14.4] | 12.4 / 13.2 | 8.1 [5.6, 14.8] | 5.7 [4.9, 6.5] | 5.4 / 6.1 | 6.6 [4.6, 12.1] |
| c_cmd | 15.5 [13.9, 16.9] | 14.5 / 16.4 | 9.1 [6.3, 16.6] | 7.9 [6.3, 9.2] | 7.7 / 8.1 | 4.9 [3.3, 8.9] |
| d | 20.3 [18.3, 22.3] | 20.0 / 20.6 | 17.1 [11.5, 32.7] | 23.8 [21.2, 26.4] | 23.4 / 24.2 | 26.2 [17.7, 50.2] |
| e | 22.1 [19.5, 24.4] | 22.4 / 21.8 | 18.6 [12.5, 35.6] | 19.9 [17.6, 22.0] | 21.1 / 18.6 | 27.0 [18.2, 51.7] |
| f | 28.2 [25.9, 30.6] | 29.9 / 26.5 | 34.9 [23.6, 66.9] | 29.1 [24.7, 33.7] | 28.7 / 29.4 | 20.5 [13.8, 39.2] |
| neighbour pitch, m | 0.920 [0.916, 0.923] | 0.924 / 0.916 | 0.930 (0.924-0.942, n 3) | | | |

Smallest margins to the field interval, 60 walls: c_cmd cross 1.0, c_cmd along 1.1, c_hang cross
1.1, e cross 1.7, c_hang along 2.0 mm; c_short along 4.4, c_short cross 6.9. In block s10 alone c_cmd
along is 0.2 mm inside and e cross 0.4. Pitch 0.920 is 6 mm above the band's lower edge, true pitch
0.915. Failures 10 of 177 placements (all stroke early), 50 of 60 walls complete. Store plan c_short
cross c0_b0 19.5, c1_b0 29.0 mm RMS (v5b 54.9, 50.5). Grasp offsets per block, sd mm: first pass
radial 14.5 / 14.3, tangential 29.3 / 33.4; first - lift tangential 20.6 / 19.8 (field 37.3).

Hysteresis, measured on the 11-18 field with the deployed Psi (steps +13.65 / -6.86 sp). Slew stops
(`hydraulics/cache`, set velocity after Psi, encoder velocity): of 19 stops in -q1, 17 kept moving
until sp changed sign, 8 of them with sp at the -6.86 step, below the -q1 edge 12.9, for 0.3-1.8 s;
2 closed at sp 7.1 and 7.5. Over all 11-18 runs, 16 such spans: 1.0 s (0.4-4.3), moving throughout
at 6.2 mrad/s, 8.0 mrad. So the latch to the sign change is real in -q1. In +q1 all 32 stops ran to
the sign change, but the +13.65 step sits 0.8 sp under the edge, so they carry no closing edge. A
closing edge read off the field alone is bounded by the step and biased by the 0.2 s sp -> v delay,
so the value comes from the replays: travel over the spans where sp sits in the step region after a
move, crane vs open-loop replay, 24 segments (place + transfer), creep at its mean (0.24, for
+1 / -7 0.29):

| spans, travel sum mrad | crane | hysteresis 0 | 4 | 8 | +1 / -7 |
|---|---|---|---|---|---|
| +q1, n 7, sp 13.8, 0.7 s | 49.2 | 45.2 | 61.7 | 80.1 | 49.4 |
| -q1, n 6, sp 7.3, 0.9 s | 51.0 | 25.6 | 32.2 | 55.3 | 48.6 |

Interpolated: +1.0 and -7.3 sp; per span median +1.3 (n 7) and -6 (n 5 of 6).
The campaign ramps' 8 is too large in +q1. At 5-10 sp/s the 0.2 s delay alone can widen a ramp's
rising - falling gap by 2-4 sp. 11-16 ran Psi 1116 (steps 1-3 sp): no step region to read.
Opening from rest, 11-18, sp at t - 0.2 s: +q1 13.8 (IQR 13.7-15.1, n 42), -q1 9.5 (IQR 7.1-17.4,
n 14) against the H edges 14.5 / 12.9; part of the -q1 hold may be a lower -q1 edge, which the
spans cannot tell apart from hysteresis.

Changelog v5b -> v5c: `--chain-hyst` takes `S` or `S+,S-` and the slew defaults are +1 / -7 sp
(were 8 / 8; v5b: `--chain-hyst` with `chain_hyst` [8, 8] in `--act-params`). Creep refit under
it, all 12 N(0.24, 0.51) -> N(0.29, 0.47). Replay at the creep's mean (train 8 / held out 3): entry b +1.1 (abs
3.7), load-off +1.7 / +10.4, stroke +1.5 mrad, close to v4 (+1.2, 3.7, +1.1 / +9.4, +1.6). The +8
of v5b gave the better entry b (abs 1.6), but its +q1 step-region travel is 63 % above the crane's.

### v5b 2026-12-17: not passed, 14 of 15 rows (c_short cross)

    ./gate.py ~/cbs_replay_1118/gate/g5b/h8_o1_r05_t25_g15_k24_51/wall*.csv  # runs: r363/cal5b.sh CFG

As-run config (`study.py` WORLD + CHAIN + EMPIRICAL): v5 with the slew creep refit under
hysteresis 8, N(0.24, 0.51) mrad/s, and one random stream per source. 3 plans x 10 seeds, code
ce471da. Cell dirs `hH_oO_rRR_tTT_gGG_kMM_SS` (creep mean, sd x0.01 mrad/s). `cal5b.sh` refuses a
dirty, unsynced or empty `REV` and a cell whose flags or `REV` changed. The draws differ from v5,
so v5b is the reference.

| term | sim along | v5 along | field along | sim cross | v5 cross | field cross |
|---|---|---|---|---|---|---|
| b | 13.1 [11.4, 14.7] | 13.1 | 13.5 [9.3, 24.7] | 12.3 [10.3, 14.2] | 14.0 | 11.9 [8.2, 21.8] |
| c_short | 26.1 [21.6, 30.0] | 25.9 | 14.4 [9.9, 26.2] | **27.5 [16.6, 37.4]** | 25.6 | 12.2 [8.4, 22.3] |
| c_hang | 13.3 [10.9, 15.7] | 13.2 | 8.1 [5.6, 14.8] | 7.4 [6.0, 8.7] | 6.6 | 6.6 [4.6, 12.1] |
| c_cmd | 15.3 [13.2, 17.2] | 13.8 | 9.1 [6.3, 16.6] | 7.9 [5.8, 9.8] | 7.5 | 4.9 [3.3, 8.9] |
| d | 24.4 [20.0, 28.5] | 24.0 | 17.1 [11.5, 32.7] | 27.6 [22.5, 32.2] | 28.1 | 26.2 [17.7, 50.2] |
| e | 23.0 [18.9, 26.9] | 23.1 | 18.6 [12.5, 35.6] | 20.7 [17.6, 24.3] | 20.8 | 27.0 [18.2, 51.7] |
| f | 30.5 [26.5, 34.2] | 27.1 | 34.9 [23.6, 66.9] | 28.8 [22.2, 35.1] | 27.0 | 20.5 [13.8, 39.2] |
| neighbour pitch, m | 0.925 [0.919, 0.930] | 0.916 | 0.930 (0.924-0.942, n 3) | | | |

c_short along is 0.1 mm inside its bound, c_cmd cross 1.0 mm. True pitch 0.917. Failures 8 of 88
placements (7 stroke early, 1 in-air final miss), 22 of 30 walls complete. Grasp offsets, sd mm:
first pass radial 14.7, tangential 29.6; first - lift tangential 21.1 (field 37.3 [25.7, 68.1]).

c_short cross comes from the store plan alone (c0_b0 54.9, c1_b0 50.5 mm RMS, the other plan slots
19 or less). It splits by seed: a slew error of -5 mrad or less at the end of entry b goes with
45-101 mm, +1 mrad or more with 19 mm or less. The deployed Psi steps small negative u to sp -6.86;
on the falling branch the valve stays open while |sp| + 8 = 14.9 exceeds the -q1 edge 12.9, so the
slew keeps moving until u changes sign. The hold needs a hysteresis above 12.93 - 6.86 = 6.1 sp.
The measured 4-13 sp (median 8.2) straddles it, which is why 4 sp passes. The reset on sign change
is not measured. The campaign ramps cross zero at 5 sp/s without Psi, where the carried reach (8 at
most) is below both edges, so the next side opens at its rising edge (-13 and -14.5 sp) with or
without the reset. Without the reset a flip from -6.86 to +13.65 would reopen the valve at once
(14.9 > 14.48), so the reset does not cause the overshoot.

Changelog v5 -> v5b. Random streams: run_wall, perception and the creep each seeded a generator
with `--seed`, so the first grasp yaw, the perception draws and the creep shared standard-normal
draws, and `--in-hand-bias 0` shifted the later yaw draws. Now `actuation.stream(seed, source)` gives
one generator per source (perception, shift, yaw, tilt, bias, creep). v2-v5 numbers carry the shared
draws. The v5 cell rerun under the new streams (old creep) gives c_short along 26.3 and c_hang
along 14.9, both 0.1 mm out, and c_short cross 28.1: the draws move rows by more than these margins.
Creep refit as before (recorded - sim slew velocity while the boom is commanded down and |u_sw| < 2
mrad/s), hysteresis 8 on: all 12 N(0.30, 0.47) -> N(0.24, 0.51), train 8 N(0.21, 0.21) -> N(0.19,
0.25). Replay of the 12 place segments, slew error sim - crane in mrad, median (train 8, held out 3):

| hysteresis, creep | entry b | abs entry b | load-off | load-off held out | over the stroke |
|---|---|---|---|---|---|
| off, off | -0.2 | 2.5 | -4.0 | +1.5 | -2.6 |
| off, 0.30 (v4, v5 creep) | +1.2 | 3.7 | +1.1 | +9.4 | +1.6 |
| 8, off | +0.4 | 0.8 | -1.2 | +1.5 | -2.3 |
| 8, 0.24 (v5b) | +1.6 | 1.6 | +3.8 | +9.8 | +1.0 |

Hysteresis takes the slew stop at entry b from 2.5 to 0.8 mrad; the creep restores the stroke. Other
changes: the occluder ray-casts scans with every cloud source off (study B noise0, off), which
skipped it before; a transfer segment without the rail joint stops run_wall; `sync_remote.sh` writes
`REV` after the transfer; `study.py` refuses a dirty, unsynced or empty `REV` and results without
`flags.txt` or `REV`. Jaw occlusion needs `mj_multiRay` with the `normal` argument: tested on MuJoCo
3.9.0 and 3.15.0 (cds-ebc, dev container); 3.3.7 raises TypeError. The pickup reading keeps the
jaws: the tree captures the pickup grasp offset after the jaws close (`subtree_pick_block.xml`), and
a reading moves by 2 mm at most with occlusion (v5, paired).

### v5 2026-12-17: not passed, 14 of 15 rows (c_short cross)

    ./gate.py ~/cbs_replay_1118/gate/g5/h8_o1_r05_t25_g15/wall*.csv  # runs: r363/cal5.sh CFG

As-run config (`study.py` WORLD + CHAIN + EMPIRICAL): v4 + `--chain-hyst` (8 sp) + `--jaw-occlusion`
+ `--grasp-tilt-sd 0.015` (in-hand tilt about the jaw axis, contact analysis); in-hand bias as v4.
3 plans x 10 seeds, code 1ac28fe. Every g5 cell dir (`hH_oO_rRR_tTT[_c0][_gGG]`: hysteresis sp,
occlusion, bias mm, creep off, tilt mrad) holds `flags.txt` and `REV` (`sync_remote.sh`).

| term | sim along | v4 along | field along | sim cross | v4 cross | field cross |
|---|---|---|---|---|---|---|
| b | 13.1 [11.5, 14.7] | 13.7 | 13.5 [9.3, 24.7] | 14.0 [12.5, 15.3] | 14.2 | 11.9 [8.2, 21.8] |
| c_short | 25.9 [21.8, 29.4] | 24.9 | 14.4 [9.9, 26.2] | **25.6 [16.6, 34.1]** | 15.1 | 12.2 [8.4, 22.3] |
| c_hang | 13.2 [10.7, 15.4] | 13.5 | 8.1 [5.6, 14.8] | 6.6 [5.3, 7.8] | 4.9 | 6.6 [4.6, 12.1] |
| c_cmd | 13.8 [11.6, 15.9] | 13.3 | 9.1 [6.3, 16.6] | 7.5 [5.5, 9.2] | 6.9 | 4.9 [3.3, 8.9] |
| d | 24.0 [20.2, 27.9] | 17.9 | 17.1 [11.5, 32.7] | 28.1 [22.9, 33.7] | 23.8 | 26.2 [17.7, 50.2] |
| e | 23.1 [18.7, 27.0] | 25.0 | 18.6 [12.5, 35.6] | 20.8 [17.4, 24.7] | 21.0 | 27.0 [18.2, 51.7] |
| f | 27.1 [23.3, 31.9] | 37.1 | 34.9 [23.6, 66.9] | 27.0 [21.4, 32.4] | 28.8 | 20.5 [13.8, 39.2] |
| neighbour pitch, m | 0.916 [0.912, 0.920] | 0.916 | 0.930 (0.924-0.942, n 3) | | | |

c_short along passes by 0.3 mm. Pitch on the +-10 mm band; true pitch 0.916 (v4 0.913, the tilt).
Grasp offset lidar - FK TCP, sd in mm, pooled (within-wall), bias 0 cells without tilt:

| | sim v5 | occlusion, bias 0 | no occlusion, bias 0 | field |
|---|---|---|---|---|
| first pass radial | 15.2 (9.4) | 13.3 (7.4) | 13.3 (7.5) | 9.0 [6.2, 16.4] |
| first pass tangential | 24.3 (25.7) | 18.8 (4.8) | 18.9 (5.3) | 25.0 [17.2, 45.6] |
| first - pickup radial | 19.0 (10.7) | 16.6 (8.6) | 16.6 (8.7) | 29.9 [20.6, 54.6] |
| first - pickup tangential | 28.9 (25.7) | 17.9 (7.4) | 17.7 (7.2) | 37.8 [26.0, 69.0] |
| first - lift radial | 17.0 (8.3) | 16.6 (8.6) | 16.6 (8.7) | 17.6 [12.1, 32.1] |
| first - lift tangential | 18.0 (6.4) | 17.9 (7.4) | 17.7 (7.2) | 37.3 [25.7, 68.1] |
| in-hand yaw, mrad | 26.7 | 29.7 | 30.1 | 31.0 [21.3, 56.6] |

Changelog v4 -> v5. Jaw occlusion: the PZS100 visual meshes (frame, rails at the plant's q8, 0.187 m
as recorded) ride on the carried block in the ray-cast, their own returns dropped as blockpose's
self-filter does. They hide 9-36 % of the block's returns (rail posts over the top-face ends, the
pad bar on the side face), but the known-box fit barely moves: c0_b0 pickup readings paired by seed,
occlusion - none radial -0.2 sd 0.2, tangential -0.1 sd 0.4, max 2 mm. The grasp offsets are the
same with and without it (table), so occlusion explains none of the in-hand bias and the bias stays
at 5 / 25 mm, no new grid. Not modelled: gripper returns the self-filter keeps (inner clearance
8 cm) joining the block's cluster. Hysteresis 8 sp is what moves c_short: wall_2_1_store c0_b0
ends entry b at -6.9 mrad slew error (v4 +3.5). With Psi's -6.9 step the falling branch reads
|sp| + 8 = 14.9, past the -q1 edge 12.9, so the valve stays open until u changes sign. Without
tilt, c_short along / cross: hysteresis off (v4) 24.9 / 15.1, 4 sp 22.2 / 18.8 (c_cmd cross 9.3,
out by 0.4), 8 sp 26.0-26.5 / 26.7-28.3, 8 sp with the creep off 27.5 / 28.4 (d cross 28 -> 20).
With tilt, hysteresis 4 sp (`h4_o1_r05_t25_g15`) passes all 15 rows: c_short 22.1 / 18.6 (cross
0.3 mm inside), c_cmd cross 8.7 (bound 8.9), d 19.2 / 25.3, pitch 0.918; 5 of 86 failed, 25 walls.
Open loop (`replay.py`, 12 place segments, creep at its mean): hysteresis alone takes the median
slew error at load-off -4.0 -> +0.1 mrad, the creep alone -0.1, both +4.5. The two overlap on the
neighbours (c0_b1 -9..-4 -> 0..+6 mrad), so the creep, fitted without hysteresis, double counts there.
Failures 7 of 84 placements (5 stroke early, 2 in-air final miss), 23 of 30 walls complete.

### v4 2026-12-10: passed, 15 of 15 rows

    ./gate.py ~/cbs_replay_1118/gate/g4/r05_t25_s00/wall*.csv  # runs: g4/cal4.sh CFG (rRR_tTT_sSS)

As-run config (`study.py` WORLD + CHAIN + EMPIRICAL): v3 with `--grasp-shift-sd 0` and the in-hand
bias per axis, `sequence.IN_HAND_SD` radial 5 / tangential 25 mm (`--in-hand-bias 1`; the grid ran
`--in-hand-bias R/23 T/23` on the old 23 mm, the same draws). 3 plans x 10 seeds; grid and scoring
in `g4/cal_ana4.txt`.

| term | sim along | v3 along | field along | sim cross | v3 cross | field cross |
|---|---|---|---|---|---|---|
| b | 13.7 [11.9, 15.5] | 12.8 | 13.5 [9.3, 24.7] | 14.2 [12.4, 16.1] | 12.0 | 11.9 [8.2, 21.8] |
| c_short | 24.9 [21.9, 28.1] | 23.6 | 14.4 [9.9, 26.2] | 15.1 [12.4, 17.9] | 15.8 | 12.2 [8.4, 22.3] |
| c_hang | 13.6 [10.7, 16.1] | 11.8 | 8.1 [5.6, 14.8] | 4.9 [4.0, 5.7] | 6.0 | 6.6 [4.6, 12.1] |
| c_cmd | 13.3 [11.3, 15.2] | 12.7 | 9.1 [6.3, 16.6] | 6.9 [4.5, 8.8] | 8.7 | 4.9 [3.3, 8.9] |
| d | 17.9 [15.1, 20.5] | 19.8 | 17.1 [11.5, 32.7] | 23.8 [20.2, 27.8] | 24.0 | 26.2 [17.7, 50.2] |
| e | 25.0 [20.3, 29.4] | 28.9 | 18.6 [12.5, 35.6] | 21.0 [17.8, 24.4] | 25.3 | 27.0 [18.2, 51.7] |
| f | 37.1 [30.0, 43.7] | 39.7 | 34.9 [23.6, 66.9] | 28.8 [20.3, 37.3] | 37.1 | 20.5 [13.8, 39.2] |
| neighbour pitch, m | 0.916 [0.911, 0.921] | 0.917 | 0.930 (0.924-0.942, n 3) | | | |

All rows pass (pitch on the +-10 mm band). Grasp offset lidar - FK TCP, sd in mm, sim pooled
(within-wall) vs field 11-18 n 10 [chi2 95 %]:

| | sim v4 | sim v3 | field |
|---|---|---|---|
| first pass radial | 15.3 (9.9) | 31.9 | 9.0 [6.2, 16.4] |
| first pass tangential | 24.8 (26.1) | 34.1 | 25.0 [17.2, 45.6] |
| first - pickup radial | **19.1** (11.3) | 32.5 | 29.9 [20.6, 54.6] |
| first - pickup tangential | 29.4 (26.6) | 33.5 | 37.8 [26.0, 69.0] |
| first - lift radial | 17.0 (8.9) | 25.2 | 17.6 [12.1, 32.1] |
| first - lift tangential | **18.4** (6.9) | 27.3 | 37.3 [25.7, 68.1] |
| in-hand yaw, mrad | 27.6 | 29.0 | 31.0 [21.3, 56.6] |

Changelog v3 -> v4: in-hand bias isotropic 23 mm in K0 -> radial 5 / tangential 25 mm in the
crane's radial/tangential frame at the reading (the frame of the grasp offset); grasp shift 10 -> 0
mm. v3's first-pass radial 32 mm against the field's 9 is what drove it; the first-pass offset
contains the bias, so radial must stay small. Grid radial 0 / 5 / 9, tangential 20 / 25, shift 0 /
10 mm (11 cells, paired seeds): first-pass radial pooled 13.6 / 15.3 / 17.9 at shift 0, 17.7 /
19.4 / 21.6 at 10 mm; the pooled sim sd carries a per-wall mount draw the field (one calibration)
does not, within-wall it is 7.7 / 9.9 / 13.1. Shift 10 mm puts first-pass radial out at any bias,
shift 0 leaves first - pickup radial 1.5 mm under the field interval: radial 5 / shift 0 is the
cell inside on the first-pass rows; tangential 25 vs 20 puts first - pickup tangential inside.
Gate terms are inside in every grid cell but r09_t20_s00 (c_hang cross). First - lift tangential
is out in every cell: the bias is constant per grasp, so it cancels between lift and first pass,
but the field moves 37 mm tangentially there (diagnostic only, nothing in the sequence uses the
lift reading). A bias that changes with the pose between lift and place would carry it.
Failures 8 of 86 placements (6 stroke early, 2 in-air final miss), 22 of 30 walls complete.

### v3 2026-12-10: passed, 15 of 15 rows; first-pass radial grasp offset 32 vs 9 mm

    ./gate.py ~/cbs_replay_1118/gate/g3/s01_c12/wall*.csv  # runs: g3/run3.sh DIR PLAN SEED [flags]

As-run config (`study.py` WORLD + CHAIN + EMPIRICAL): `--perception perception --elastic elastic
--act-chain --chain-axes sw --chain-band --chain-creep --act-params '{"chain_creep": {"sw": [0.0003,
0.00047]}}' --act-map --act-delay --act-stick --in-hand-bias 1 --grasp-yaw-mean -0.02 --grasp-yaw-sd
0.0265 --grasp-shift-sd 0.01`. 3 plans x 10 seeds; grid and its scoring in `g3/cal_ana.txt`.

| term | sim along | field along | | sim cross | field cross | |
|---|---|---|---|---|---|---|
| b | 12.8 [11.1, 14.3] | 13.5 [9.3, 24.7] | pass | 12.0 [10.5, 13.4] | 11.9 [8.2, 21.8] | pass |
| c_short | 23.6 [20.9, 25.9] | 14.4 [9.9, 26.2] | pass | 15.8 [13.1, 18.5] | 12.2 [8.4, 22.3] | pass |
| c_hang | 11.8 [9.2, 14.1] | 8.1 [5.6, 14.8] | pass | 6.0 [5.2, 7.0] | 6.6 [4.6, 12.1] | pass |
| c_cmd | 12.7 [10.6, 14.6] | 9.1 [6.3, 16.6] | pass | 8.7 [6.7, 10.5] | 4.9 [3.3, 8.9] | pass |
| d | 19.8 [16.3, 23.3] | 17.1 [11.5, 32.7] | pass | 24.0 [20.1, 28.5] | 26.2 [17.7, 50.2] | pass |
| e | 28.9 [24.9, 32.3] | 18.6 [12.5, 35.6] | pass | 25.3 [20.6, 29.7] | 27.0 [18.2, 51.7] | pass |
| f | 39.7 [32.0, 46.8] | 34.9 [23.6, 66.9] | pass | 37.1 [29.5, 44.5] | 20.5 [13.8, 39.2] | pass |
| neighbour pitch, m | 0.917 [0.908, 0.928] | 0.930 (0.924-0.942, n 3) | pass, +-10 mm band | | | |

Changelog v2 -> v3: + `--chain-creep` (all-12 distribution), + `--in-hand-bias 1`, grasp yaw mean
-14 -> -20 mrad, grasp shift sd 40 -> 10 mm (calibrated below), every placement now takes the pickup
reading (2.7 s hold at the transfer start; csv `g_pick`, `g_lift`, `g_first`). Creep: 8-place
N(0.21, 0.21) gives d cross 19.1 [16.6, 21.5], f along 34.8; all-12 N(0.30, 0.47) d cross 24.0
[20.1, 28.5], f along 39.7 [32.0, 46.8], both inside the field interval; all-12 is the one whose sim
interval holds both field values.

Grasp shift, calibrated on the grasp offset lidar - FK TCP (radial / tangential, field: records
`analysis_2026-11-18/grasp_offset`, 11-18, n 10). sd in mm, sim (shift 0 / 10 / 20 mm) vs field
[chi2 95 %]: first in-air pass radial 30 / 32 / 39 vs 9 [6, 16], tangential 25 / 34 / 35 vs 25
[17, 46]; first pass - pickup 34 / 33 / 40 and 28 / 34 / 37 vs 30 [21, 55] and 38 [26, 69]; first
pass - lift (pickup reading + the in-hand bias) 21 / 25 / 33 and 22 / 27 / 32 vs 18 [12, 32] and 37
[26, 68]. 0 leaves first - lift tangential low, 20 mm first - lift radial high; 10 mm holds all but
first-pass radial, which no shift reaches: the isotropic 23 mm in-hand bias alone exceeds the
field's 9 mm. Yaw at the in-air pass -19 sd 29 vs field -21 sd 31 mrad.

Remaining misses: pitch 0.917 sits at the band's lower edge (field mean 0.930, true 0.916); first-pass
radial scatter (above); field c_short along and e along sit low in their sim intervals. Failures 9 of
85 placements (5 stroke early, 3 in-air final miss, 1 early contact; 5 neighbours, 4 bridges), 21 of
30 walls complete (v2 3 of 89, field 2 of 12): the in-hand bias moves blocks onto the studs.
The field radial grasp offset carries a constant -35 mm from pickup on (lidar vs FK calibration), not
modelled; the sim's -18 mm radial mean at the first pass is its own frame error.

### v2 2026-12-10: not passed, 10 of 14 terms

    ./gate.py ~/cbs_replay_1118/gate/g2/wall*.csv     # runs: ~/cbs_replay_1118/gate/run2.sh PLAN SEED

As-run config: `--perception perception --elastic elastic --act-chain --chain-axes sw --chain-band
--act-map --act-delay --act-stick --grasp-yaw-mean -0.014 --grasp-yaw-sd 0.0265 --grasp-shift-sd 0.04`
(slew on the chain, the other axes empirical). 3 plans x 10 seeds. The elastic module runs at the
carried load (contact support off the 880 kg), so the tip reads the boom un-bending at touchdown;
the block itself stays put (no release shift).

Sim RMS over all placements [bootstrap 95 % over walls]; field 11-18 RMS [chi2 95 %], mm. c_hang and
c_cmd field rows corrected for the budget's z = 0 projection on the -20 mrad truck (`gate.FIELD_FIX`).

| term | sim along | field along | | sim cross | field cross | |
|---|---|---|---|---|---|---|
| b | 13.0 [11.4, 14.5] | 13.5 [9.3, 24.7] | pass | 11.0 [9.0, 12.8] | 11.9 [8.2, 21.8] | pass |
| c_short | 20.1 [16.5, 23.7] | 14.4 [9.9, 26.2] | pass | 14.4 [11.7, 16.9] | 12.2 [8.4, 22.3] | pass |
| c_hang | 9.7 [8.1, 11.4] | 8.0 [5.5, 14.7] | pass | 4.9 [4.2, 5.6] | 6.3 [4.4, 11.6] | pass |
| c_cmd | 12.7 [10.6, 14.7] | 8.5 [5.8, 15.5] | pass | 8.4 [6.0, 10.3] | 5.7 [3.9, 10.4] | pass |
| d | 11.8 [10.6, 13.2] | 17.1 [11.5, 32.7] | pass | 14.3 [12.8, 15.7] | 26.2 [17.7, 50.2] | **low** |
| e | 15.7 [13.5, 18.1] | 18.6 [12.5, 35.6] | pass | 14.0 [11.7, 16.0] | 27.0 [18.2, 51.7] | **low** |
| f | 20.2 [17.7, 22.6] | 34.9 [23.6, 66.9] | **low** | 15.4 [13.2, 17.6] | 20.5 [13.8, 39.2] | pass |
| neighbour pitch, m | 0.912 [0.908, 0.915] | 0.930 (0.924-0.942, n 3) | **low** | | | |

Remaining misses, unexplained: the +theta1 slew creep over the stroke that the measured chain does
not make (open-loop replay 2.5 mrad short, median; truck tilt, spool hysteresis, floor ruled out) ->
d cross, f along; the neighbour held against c0_b0 through the stroke and the +36 mm release
offsets -> pitch; e cross is mostly refine - FK at load-off. Changelog, v1 table and the evidence:
`~/cbs_replay_1118/gate/README.md`.


`--in-hand-bias S [S_t]` (empirical, off by default): every lidar reading of the block in the jaws is
off by a per-placement draw, radial / tangential at the reading, sd `sequence.IN_HAND_SD` x S (v4 5 /
25 mm; v3 23 mm isotropic in K0, sizing below); the ground readings
(refine, the absolute-placement pickup) are not. Size: field refine - FK at load-off 26 / 28 mm RMS
(n 11) against the sim's 13 / 13. Why a reading and not block motion at release: the field shows it
as large on the bridges (-29, -35 mm along), whose studs leave 10 mm of play, and the in-air passes
repeat to a few mm (constant per grasp). Mechanism (gripper occlusion of the top face, compliance
below the tilt encoder) not identified. Check, as-run + `--in-hand-bias 1`, 24 walls (seeds 0-7):
e 26.7 / 22.6, f 30.6 / 24.1 mm, all four inside the field interval (were e cross 14.0 low, f along
20.2 low); pitch unchanged 0.912 (true 0.909 -> 0.913); failures 7 of 67 placements (base 3 of 89;
field 2 of 12), more bridges stopping high on the studs as run2's. Pitch stays open: the sim neighbour
lands at c0_b0's face plus the yaw corner (true pitch ~0.91), the field ones 10 (run3) and 38 mm
(run2) beyond it at the leading corner; no measured mechanism.

## Improvement studies (step 8)

    ./study.py G --model h17_o1,h4_o0 --seeds 5      # both gates per model (11-16: --day 1116)
    ./study.py A --model h17_o1 --seed0 20           # LEVERS on fresh seeds, per surviving model
    ./study.py E --model h17_o1 --seed0 20           # deployed vs cmp0 on the 11-16 config

v6 (`studies_v6/<model>/`): the 11-18 gate does not pin the lever effects (v4 and v5c both pass,
yet no lost motion +19 vs +2 points), so each lever runs on every model of the sub-models the gate
barely tests that passes both gates: slew hysteresis 4 / +1-7 / 8 sp x jaw occlusion on / off,
creep refit per hysteresis on the 11-18 train 8 (`creep_fit.py`), bias as v4. 11-16 gate
(`run_wall.py --day 1116`, starts from `segments_1116.py`): 11-16 Psi and valve edges +9.2 / -7.2 sp
(`hydraulics_H/H_static.csv`, 11-16), plans rot90 and store. wall_2_1 is out: its course start at
r 7.26 m lands at the true height yet reads 0.105 m on rigid FK, over the 0.10 m touchdown gate, so
every landing counts as early contact (5 / 5, every chain); the 11-18 bend fit (model F) over-reads
at long reach (11-16 landed at r 7.2 and 8.2 m under the same gate; 11-18 landings at r 5.7-6.3 m
read 0.057-0.072 m, the sim 0.014-0.041). Store c0_b0 (r 7.09 m, 0.09-0.10 m) is marginal on both
days. A test of the 11-18 fit, not a fit target.
Gates v6 (`studies_v6/<model>/G/gate_{1118,1116}.csv`): 11-18 at 60 walls h17_o1 and h4_o1 15 / 15,
h8_o1 13 / 15 (c_short 29 / 34 mm vs field <= 26 / 22), h17_o0 as h17_o1; occlusion moves no row.
11-16 (rot90 + store): no hysteresis reproduces c_short; h17_o1 at 40 walls 26.5 [24.5, 28.4] /
21.8 [16.8, 26.7] mm vs field 46 [33, 76] / 35 [25, 58] (h8 17 / 22, h4 21 / 7 at 10 walls), signed
along mean +1 mm vs field +31 mm: an 11-16 along source the model lacks; 9 / 14 rows pass. Lever set
on h17 only (h17_o1 A, B, C, D; h17_o0 A/deployed and C), seeds 20-39: A, B, D from tree r363_v6
(20417be), C from r363_v6c (a5f72b7, tip fix da1c33d); the 11-18 deployed triplet is identical on
both trees and on ae7c009. Statistics: `paper_aic/data/studies/extract.py` -> `stats_v6.csv`.
No best-of selection. v5 (`studies_v5`): base = gate v5c; best of A/B picked by wall success
gave step_db0_cmp0 / angle0, both within the noise (+2 points), dropped.
Base = gate v4 (results `~/cbs_replay_1118/studies_v4`; v3 `studies_v3`, v2 `studies/`); A/B/C
deployed cells reuse gate g4/r05_t25_s00. B/off and D/ideal also drop the in-hand bias (a reading
error). Best of A/B, v4: cmp0 / tip_ideal (cmp0 and step_db0_cmp0 tie on walls 47 %, cmp0 by true
f RMS 44.0 vs 44.3 mm; v3 step_db05, v2 cmp0). True |f| < 50 mm per attempted block, v4 (v3, v2):
as run 54 (47, 69) %, tip 56 (54, 90), tip_ideal 74 (60, 90), cmp0 73 (56, 80), step_db05 72 (63,
79), one-scan relative tip 78 (54, 91), fully absolute column / tip 57 / 44 (57 / 52, 44 / 42); on
cmp0 one-scan tip 84, relative tip 79, plan targets column 77, fully absolute column 71; D best
combo 86 (72, 98), ideal 100 (98, 97); table `paper_aic/data/studies/cells.csv`.
Sensitivity `*_nobias` (B/tip, B/tip_ideal, D combo with `--in-hand-bias 0`: a tip lidar that does
not see the bias, mechanism unknown): tip 56 -> 71, tip_ideal 74 -> 72, D 86 -> 88. With the v3
isotropic 23 mm bias the in-air-loop cells lost most and the absolute cells tied; with v4's 5 mm
radial the relative cells lead again. `run_wall.py --absolute-placement`: plan targets,
no in-air loop, waypoint = target - pickup grasp offset (lidar - FK TCP before the transfer, held in
the radial/tangential frame); one observing in-air scan for the budget terms only. The sim is not
deterministic per seed since v5b (one stream per source): 300 rerun walls of v5 and the deployed cell
against gate v5c repeat bit for bit; before v5b (daa37a1) runs of one seed differed.

v7 (`studies_v7/<variant>/h17_o1/`, tree r363_absdiag, 5265a0f): the sim placed absolutely 78 %
true while the field counterfactual gives 0 / 8, because the sim's pickup offset moved little before
the first in-air pass. `--pickup-shift motion|scan` injects the missing change per grasp, radial /
tangential N(0, 31) / N(+27, 29) mm: field first_air - pickup (grasp_offset/offsets.csv, n 26:
tangential +29 on both days, within-day sd 36 / 45; radial mean +16 / -29 by day, not injected) less
the sim's own -13 +- 19 / +3 +- 33, which already holds the in-hand bias's 25 mm tangential. scan:
the pickup reading is off, the block stays; motion: the block moves in the jaws before the approach.
Gate 18 Nov 15 / 15 in both (scan = v6 bit for bit). Grasp offsets, not gated: motion puts the
first-pass sd at 35 / 51 mm against the field's 9 [6, 17] / 25 [17, 46], scan stays inside, so the
field favours scan. Field-style counterfactual inside the sim (`paper_aic/data/studies/cf/`):
absolute 70 % -> 34 % in both (field 0 / 8), absplace_column lidar 72 -> 25 %. Under motion the tip
cells lose 16-18 points: the tip reads the block in the jaws on the FK prior and misses the move.
run_wall csvs carry f_seat / yaw_seat: the true error against the true start block + plan offset,
what the block seats on; `extract.py` scores 'true' on it (v6 relative targets were scored against
the target built from the start block's refine, 61 instead of 73 % for deployed).

Study A edge drift (v5, not run yet): `db{075,125,15}{p,m}` scale the +q1 (`p`) or -q1 (`m`) edge
alone, deployed Psi (11-16 -> 11-18 the +q1 edge moved 9 -> 15); `step_db...` the same with Psi
re-matched to the drifted edge.

Study A slew machines (chain knobs; `study.py --list`): `db05`/`db0` = better valve (overlap x 0.5 / 0),
deployed Psi -> over-compensation, the Psi step now lands 9-15 mrad/s into the flow; `step` = Psi
re-matched on today's valve (step onto the H = 2 mrad/s edge, both sides); `step_db05`/`step_db0` =
better valve, Psi re-matched (step x the scaled edge, db 0: no step, continuous from v = 0);
`cmp05`/`cmp0` = less / no lost motion; `step_cmp0`, `step_db0_cmp0` combinations. Before eb5aaa0
the step ignored the deadband scale and db 0 left a 16 mrad/s jump at u = 0+: step_db0 / db0 runs
from then are invalid. Genuine, kept: a symmetric step is a 2 mrad/s relay at u = 0; with the
P-only slew JTC it overshoots -theta1 corrections across the lost-motion band (`step`: in-air loop
misses alternate +-80 mm on wall_2_1_store) and, with no lost motion (`step_cmp0`), locks onto the
2.8 s pendulum and hunts up to 100+ mrad.

### Tip lidar under the PZS100, one-scan relative (8c02b7d, da1c33d)

The tip lidar sits 0.35 m back and 0.10 m up of K5, about as far back as the inner telescope carries
it (it stands q4 + 0.06 m out of the outer tube, 0.44-1.22 m at the 11-18 transfers). From there the
PZS100 frame (0.72 x 0.93 m, 0.72 m above the block top, wider than the block) and the rails hide
every side face and 72-94 % of the top: 8 % of the block's rays reach the tip (column 83 %). The
visible patch lies between block edges whose outsides the frame hides too, so no free edge anchors
the box, and top returns alone fix no xy: v5 read the patch centre, 100-230 mm off and flipping scan
to scan. blockpose has an FK prior for the block in the PZS100 (`detector.yaml` pose_priors.fk);
`_box_fit` now takes it along an axis cut on both sides, moved just enough to hold the returns. The
prior is what the BT believes (rigid FK TCP + 1.05 m along its z, TCP yaw), 48-76 mm off the truth.
Static, block in the jaws at the 9 transfer starts, all sources, 4 seeds x 10 scans, lidar - truth
RMS radial / tangential: tip 93 / 121 (p95 285) -> 35 / 31 mm (p95 37), column 33 / 26 either way.
Column readings are bit-identical, static and closed loop (rel_column_dep = gate g1118 h17_o1 wall
for wall), so the gate is untouched.

`--measure relative` (study C `scan`) read each block alone with the frame sources zeroed and never
called `measure_relative`. Now every in-air reading of a block whose target was set against a placed
block (neighbour, bridge: refined c0_b0) is block - reference from one scan + the reference's refined
pose, which is also the reference's prior (blockpose request prior; without it the reference, partly
under the load, flipped up to 430 mm and store c0_b1 ran out of in-air passes). Course start, plan
targets and scans that miss the reference read absolute; the csv counts both (`n_rel`, `n_abs`).

h17_o1, 11-18, seeds 0-9 x 3 plans (`~/cbs_replay_1118/tip_fix/`); o0 = occlusion off, seeds 0-4,
column twin gate g1118 h17_o0. Rate: true |f| < 50 mm per placement, unreached = failed. Internal:
block - (true c0_b0 + plan offset), neighbour and bridge, so c0_b0's refine error drops out.

| cell | walls | rate | walls ok | f RMS along / cross mm | internal along / cross mm | one-scan reads |
|---|---|---|---|---|---|---|
| rel_column | 30 | 60 % | 10 % | 37 / 34 | 25 / 36 | |
| rel_tip | 30 | 71 % | 30 % | 29 / 34 | 25 / 41 | |
| scan_column | 30 | 59 % | 10 % | 38 / 34 | 26 / 36 | 4433 / 6438 |
| scan_tip | 30 | 70 % | 37 % | 31 / 35 | 26 / 36 | 3562 / 6577 |
| abs_column | 30 | 50 % | 20 % | 43 / 33 | 32 / 38 | |
| abs_tip | 30 | 57 % | 33 % | 34 / 33 | 28 / 44 | |
| absplace_column | 30 | 72 % | 47 % | 31 / 27 | 20 / 21 | |
| absplace_tip | 30 | 63 % | 30 % | 30 / 39 | 25 / 24 | |
| rel_column o0 | 15 | 64 % | 13 % | 36 / 37 | 26 / 41 | |
| rel_tip o0 | 15 | 73 % | 33 % | 30 / 27 | 22 / 39 | |

Tip and column tie within the noise (90 placements, about +-10 points); v5 had the tip 28-46 points
below. The geometric gain does not show: under the PZS100 the tip reads the block in the jaws on FK
along the hidden axes, so its error is FK's, which no single scan cancels, and a reference refined by
the same lidar already cancels the constant frame errors, so one scan adds nothing over the deployed
relative targets. Not modelled: the open gripper over the placed block at the refine (the occluder
goes at release), which flatters the tip's refine of c0_b0.

## Source attribution (study S, feat/attribution)

    ./study.py S --model h17_o1 --seed0 20 --extra "--pickup-shift scan"     # S1 screen, 22 cells
    ./study.py S --cells LKACBG,AC,LcalKel,tilt,hold18 --list

A cell names the source groups it idealises, in this order; `deployed` idealises none and has
A/deployed's flags (test_study.py). Byte-identical csvs at 32d6aff: S/deployed = v7 A/deployed (60/60,
seeds 20-39), S/B = v7 B/bias0, S/AC = v7sep D/act_ideal (seed 20). Any spelling in order runs (`LcalKel`), a group alone takes all its parts:

| group | parts | idealised by |
|---|---|---|
| L lidar | cloud, cal | noise, sampling, distortion, merge = 0; angle_scale, mount = 0 |
| K kinematics, elasticity | enc, el (gain, self, load) | encoder_scale, direction = 0; fk_chain = 0 + `--elastic elastic_stub` (rigid FK true: also tip zero 17.4 mrad and hang 1.015 -> 1.05 m); `--elastic-scale gain\|self_weight\|payload=0` alone |
| A actuation | sw, ax | slew chain -> C3 as fitted; boom..rotator `--act-*` -> C3 as fitted; both: D/act_ideal's plant |
| C creep | | `--chain-creep 0` |
| B in-hand bias | | `--in-hand-bias 0` |
| G grasp | yaw, tilt | grasp yaw mean and sd 0; tilt sd 0 |

Added sources: `tilt` (`--truck-roll -0.0201 --truck-pitch 0.0002`, 18 Nov), `hold18` / `hold30`
(`--release-along`; 19 mm [2, 37] puts the neighbour pitch on 18 Nov's 930 mm, hold18 gives 929 mm
[925, 933]). New flags, off by default:
- Mechanism cells (`mech0`, `mech` = + hold-off, `mcreep`, `mdesc`, `mech_psi1116`, 16 Nov:
  `mech1116` frozen on 18 Nov, `mech1116e` with that day's valve edges, `mech1116T` on the 18 Nov
  lidar mount): `--chain-step-flow` (slew valve table at the Psi step: 2.69 mrad/s at sp 13.73),
  `--act-descent` (boom lowering with a block carried, on the `--act-*` layer), `--pickup-shift mixed`
  (radial misread, tangential motion), `--lidar-tf-nominal` (column lidar mount of 16 Nov),
  `--trace` (`.npz` log of every set-down). Roll and the Psi step give the in-air slew creep with
  no injection; `mech` is not a better twin than `deployed`. Results and limits:
  `records/analysis_2026-11-18/attribution/sim_mech/README.md`.
- `--chain-creep` acts on whatever drives the slew (chain, `--act-*` layer, plain C3), no longer only
  inside the chain, so A idealised keeps C.
- `--act-axes AX,AX`: axes the `--act-*` layer drives; an axis neither it nor the chain drives is C3
  with C3's own dead time (before, an axis left out under the chain lost its 60 ms).
- `--in-air-exit M` (`sequence.WITHIN`, 0.03), `--elastic-scale TERM=S`, `--truck-roll` /
  `--truck-pitch RAD` (gravity in K0 as `passive.gravity`; the ground stays K0's plane, i.e. a truck
  parallel to a sloped yard), `--release-along M` (neighbour moved off the face it was set against
  when the jaws open after a landed stroke; course start and bridge none).
