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
  (rotator 10 mrad), `--chain-hyst` (spool edge hysteresis, slew 4 sp x1e3). Study knobs:
  `--chain-psi-step S` (step = S x the simulated valve's edge, so step + deadband 0 = no step), `--chain-deadband S`, `--chain-compliance S`, `chain_gain`.
  Run with `--act-chain --chain-floor --chain-band --chain-backlash`.
- `--chain-creep S`: empirical stand-in for the stroke creep below, cause not modelled. While the
  boom is commanded down (u_ha < 0) and |u_sw| < 2 mrad/s the slew gets a +theta1 velocity drawn
  once per actuator build (per placement in run_wall, seeded by `--seed`) from N(0.21, 0.21)
  mrad/s, x S. Measured as replay recorded - sim slew velocity over those samples, 8 training
  place segments (pre-stroke descents creep too); with the boom not lowering the sim slew runs
  ahead instead (-0.3 mrad/s, not modelled). Replay at the mean (sd 0): stroke slew deficit,
  median over 11 places, -2.5 -> +0.5 mrad; train |error at load-off| 4.3 -> 1.5 mrad, the 3
  held-out places 3.8 -> 8.8 (one outlier each way, n too small to tell).
- `passive.py` — tip/tilt Coulomb friction 45 / 25 N m, payload com 0.95 m below K8, start at the
  model hang plus the recorded swing.

Held-out placements, median |sim - crane| at the end of the place sequence (baseline -> tuned):
slew 22 -> 8 mrad, boom 79 -> 7, arm 41 -> 8, telescope 81 -> 34 mm, rotator 62 -> 16 mrad; slew at
load-off -7.9 -> +1.1 mrad. Tilt period 2.84 vs 2.80 s, damping 0.17 vs 0.18.

Not matched yet: telescope at low speed (34 mm held out), rotator over transfers (~40 mrad), small tip
swings creep in the sim (3.6 vs 0.3 mrad). Tip encoder reads +26.7 mrad off the model hang, constant
over poses (zero offset or pin play, not separable from joint data).

## Calibration gate (step 7), v2 2026-12-10: not passed, 10 of 14 terms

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

`--in-hand-bias S` (empirical, off by default): every lidar reading of the block in the jaws is off
by a per-placement xy draw, sd 23 mm x S per axis (`sequence.IN_HAND_SD`); the ground readings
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

    ./study.py A; ./study.py B; ./study.py C --best-act X; ./study.py D --best-act X --best-perc Y
    ~/cbs_replay_1118/studies/run_all.sh     # all four, best of A/B picked by true wall success

Base = gate v2; A/B/C deployed cells reuse gate g2. `run_wall.py --absolute-placement`: plan targets,
no in-air loop, waypoint = target - pickup grasp offset (lidar - FK TCP before the transfer, held in
the radial/tangential frame); one observing in-air scan for the budget terms only. The sim is not
run-to-run deterministic (two daa37a1 runs of one seed differ from the second block on).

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
