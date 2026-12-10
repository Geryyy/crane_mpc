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
  `--chain-psi-step S` (step = S x H edge), `--chain-deadband S`, `--chain-compliance S`, `chain_gain`.
  Run with `--act-chain --chain-floor --chain-band --chain-backlash`.
- `passive.py` — tip/tilt Coulomb friction 45 / 25 N m, payload com 0.95 m below K8, start at the
  model hang plus the recorded swing.

Held-out placements, median |sim - crane| at the end of the place sequence (baseline -> tuned):
slew 22 -> 8 mrad, boom 79 -> 7, arm 41 -> 8, telescope 81 -> 34 mm, rotator 62 -> 16 mrad; slew at
load-off -7.9 -> +1.1 mrad. Tilt period 2.84 vs 2.80 s, damping 0.17 vs 0.18.

Not matched yet: telescope at low speed (34 mm held out), rotator over transfers (~40 mrad), small tip
swings creep in the sim (3.6 vs 0.3 mrad). Tip encoder reads +26.7 mrad off the model hang, constant
over poses (zero offset or pin play, not separable from joint data).

## Calibration gate (step 7), 2026-12-10: not passed

    ./gate.py ~/cbs_replay_1118/gate/g1/wall*.csv     # runs: ~/cbs_replay_1118/gate/run.sh PLAN SEED

As-run config: `--perception perception --elastic elastic --act-chain --chain-axes sw --chain-band
--act-map --act-delay --act-stick --grasp-yaw-sd 0.030 --grasp-shift-sd 0.04 --release-shift -0.013`
(slew on the chain, the other axes empirical: better hold-out replay per axis). 3 plans x 10 seeds.

Sim RMS over all placements, [bootstrap 95 % over walls]; field 11-18 RMS [95 %], mm.

| term | sim along | field along | | sim cross | field cross | |
|---|---|---|---|---|---|---|
| b | 12.9 [11.5, 14.2] | 13.5 [9.3, 24.7] | pass | 10.4 [8.4, 12.2] | 11.9 [8.2, 21.8] | pass |
| c_short | 19.9 [16.7, 23.4] | 14.4 [9.9, 26.2] | pass | 14.2 [11.4, 16.9] | 12.2 [8.4, 22.3] | pass |
| c_hang | 10.1 [8.3, 11.8] | 16.1 [11.1, 29.5] | **low** | 5.5 [4.7, 6.3] | 16.0 [11.0, 29.2] | **low** |
| c_cmd | 13.3 [11.3, 15.0] | 9.7 [6.7, 17.8] | pass | 9.1 [6.8, 10.9] | 11.3 [7.8, 20.6] | pass |
| d | 13.4 [12.0, 14.7] | 17.1 [11.5, 32.7] | pass | 15.9 [14.3, 17.4] | 26.2 [17.7, 50.2] | **low** |
| e | 16.6 [14.5, 18.8] | 18.6 [12.5, 35.6] | pass | 13.2 [11.0, 15.7] | 27.0 [18.2, 51.7] | **low** |
| f | 20.4 [17.6, 23.0] | 34.9 [23.6, 66.9] | **low** | 17.4 [14.9, 20.1] | 20.5 [13.8, 39.2] | pass |
| neighbour pitch, m | 0.912 [0.908, 0.916] | 0.930 (0.924-0.942, n 3) | **low** | | | |

Walls complete 24/30, placements 82/88: 5 stroke early (4 on run5 at 6.3-7 m, mostly the bridge),
1 in-air final miss. Field: 1 false early (run5 c0_b0, retried) and 1 abort (run2 bridge) in 9.
Run time 205 / 214 / 224 s per wall (d45 / rot90 / store), ~1.1x real time with 6 in parallel
(~1.5x alone).

**Gate: not passed.** 9 of 14 terms inside; every miss is the sim being too *tight*, never too
loose, and all sit in contact/touchdown/hang terms:

- c_hang: at the course start and the bridge there is no lidar in entry b, so c_hang is FK-frame
  only, and the sim's pendulum frame barely changes between the in-air capture and entry b (model:
  tip-reading change <= 2 mrad, Coulomb stick <= 5 mrad). The field shows -18..-32 mm there with the
  tip/tilt encoders calm (< 1 mrad sd at entry b in the replay segments). Source unknown; not tuned.
- pitch, f along, e: the field neighbours were held off by c0_b0 and released +36 mm further out
  (wiki labday_2026-11-18_error_sources 5.1); the sim neighbour lands -9 mm (e along) and the pitch
  0.912 m, like Gazebo after 345. The hold-off/tilt contact is not reproduced.
- d / e cross: the field's -14 mm touchdown bias (e_td, "TCP moves across when the jaws open",
  unexplained in the wiki) is absent; sim e_td cross +5 mm. The -13 mm release shift moves the block
  in the sim, while the field number may be the TCP moving off a resting block; left as given.

No parameter was changed after the first gate run: none of the misses has a measured, physical knob
(contact stiffness/friction, tip IMU dynamics and jaw-opening kinematics are unmeasured).

Details and the actuation choice: `~/cbs_replay_1118/gate/README.md`.
