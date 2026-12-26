# Set-down drift, 18 Nov: block off-centre in the jaws (protocol, before the option and any run with it)

Diagnosis and scripts: `records/analysis_2026-11-18/attribution/setdown_drift/`. 18 Nov only.

**Cause.** The lowering starts its straight line at the measured tool position and the IK puts the tool into the arm plane, so
a tool that hangs out of the plane gives a slew reference step; the open slew valve then runs ahead of it. The simulated tool
hangs 17-20 mrad out of the plane in every plan (truck roll, block centred). The crane's hung in the plane in the three store
set-downs, because the block sat off-centre in the jaws: loaded less empty tilt at the pickup is -25, -15, -28 mrad there, and
turns with the rotator. Swaps already seen (15 walls): the crane's hang at the set-down in place of the simulated one, the
stroke without the step, lift 1.5 m.

**Option** `--grasp-com FILE`: centre of mass of the block in the jaws, m in the mount frame, per plan and slot; off by default.

**Value** `grasp_com_1118.json`, rule in `grasp_com.py`: tilt joint loaded less empty, same station, before the transfer; tip
joint less plumb and tip model, less its mean over the 9 grasps. The set-down is not used. Nothing is fitted to a test-2 term.
Only the mass moves: the block's geometry and the lidar's in-hand bias stay, so the measured in-hand offset is not counted twice.

**Run.** One cell C: candidate v2 flags + the option, seeds 20-24, three plans, against N (candidate v2, same seeds). No
second value, no rerun with another rule.

**Predictions**, paired by seed and slot, 95 % over walls:
1. lateral hang at the start of the lowering, store: mean change in [+5, +15] mrad.
2. slew error at first contact, store: mean change below -3 mrad, interval below 0. d45 and rot90: within +-4 mrad.
3. slew part of the drift: cell median inside the field value's 5-95 % range by test 2's scorer.
4. touchdown term: |mean change| < 5 mm (the option should not touch it).

**Accept** if all hold:
- 1 and 2 are met;
- the drift along the wall falls: RMS over the 8 field slots (slot mean squares), interval of the paired change below 0;
- no test-2 term that is inside in N is outside in C, except terms whose median moves toward the field value;
- the in-air sequence still works: settle timeouts at most 2 more than N, complete walls at most 2 fewer.

Otherwise not accepted; the option stays off.

## Result (149730f, cell C against N, 15 walls; field slots, bootstrap over seeds)

Not accepted; `--grasp-com` stays off.
- Missed: store hang +3.6 [-1.6, +7.7] mrad; drift RMS 33.0 -> 34.7 mm, +1.7 [-5.1, +7.7]; three test-2 terms pushed out, away
  from the field (pre-lowering miss across, in-air hang along, touchdown across).
- Met: store slew error -3.5 [-5.0, -2.3] mrad; slew part of the drift inside; touchdown -0.2 mm; no settle timeouts, 11 of
  15 walls complete as in N.
