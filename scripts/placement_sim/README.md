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
