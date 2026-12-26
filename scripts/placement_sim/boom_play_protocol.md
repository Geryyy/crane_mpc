# Play between the boom and its encoder, 18 Nov (protocol, before the option and any run with it)

Measurement and scripts: `records/analysis_2026-11-18/attribution/boom_play/`. 18 Nov only.

**Measured.** The boom's root (IMU id12, 0.27 m from the pivot) turns without the encoder: in the direction of the command, not with the load (load off, -83 kN: +0.2 mrad; load on, +119 kN, boom commanded up:
+10 mrad, up). One play and one zero fit all five bags at rest to 2.3 mrad (5.0 without play) once the truck's tilt is taken out. Width, loaded boom, 25 s before the in-hand reading to contact: 13.0 [12.5, 13.5];
from the reading to contact alone 11 to 12; lidar blocks, with the simulation's hang held: best 12 of 10, 12, 14. **Value: 12 mrad**, range 11 to 13. An effective value: a softer, wider play fits the path a little better and the change from reading to contact worse.
Every set-down happens with the boom at the low end, and the present boom error (gain 22.9 permil, offset, hang) describes the crane there. So the play goes from 0 to +12 mrad **above** the present error; nothing else changes. With this the
lidar blocks are left with 21.8 mm (25.7 without play, 30.0 with the play centred, 21.8 with gain and offset refitted). The boom spring (load, end IMU) stays: the root does not turn with the load.

**Option** `--boom-play W` (rad), off by default. The plant's boom joint stays the true boom (the actuator drives it). The encoder stands until the boom has crossed W. The reported angle and speed go through the hardware's filter
(encoder and root gyro, `epsilon_crane_hardware.cpp`, `crane_hardware.ros2_control.yaml`; rebuilt from the raw signals to 0.02 mrad, 0.05 mrad/s). Reported values feed the JTC, its start and hold points, planner and grip server, the tool point,
the lidar's prior and the height gates. Tip and tilt stay as they are: on the crane id16 less id15, relative to the true boom, so they hold the hidden turn by themselves. The lidar rides on the column and does not see the boom.
A placement starts at the high end (the loaded lift came up) with the reported angle equal to the recorded one.

**Cells**, candidate v2 flags, seeds 20-24 (three plans) and store seeds 25-39: N candidate v2 (V2); I `--in-hand-bias 0`; P `--boom-play 0.012`; **Q `--boom-play 0.012 --in-hand-bias 0`**. One value, one run. Not combined with other options.
Statistics as in `in_hand_protocol.md`: field slots only, pairs by plan, slot and seed, slot mean squares averaged, 95 % over seeds (one draw for all plans), every result also without the store top block.

**Known before:** N and I (seeds 20-24) and an open-loop estimate from N's finished runs (the controller did not feel the play): boom above the middle of the play at the reading in 0.86 of the set-downs (0.35 within 1 mrad of the end), walk-off
across mean -30 mm, sd between slots 11.

**Predictions**, Q:
1. boom above the middle at the in-hand reading in 0.75 to 1.0 of the set-downs, mean over the field slots (crane 4 of 8, store 0 of 3); at contact at the low end in 0.95 or more.
2. estimate off the block across the wall between reading and contact: mean over slots -24 to -36 mm, sd between slots 7 to 13 (crane -21.0 [-35, -6], 21.6, lidar, 7 slots; N -11, 2.5).
3. touchdown term: across 26 to 36 mm (field 25.6; N 22, I 14), along 18 to 28 (field 17.4; N 29, I 18). P: across 30 to 40, along 29 to 40.
4. set-down drift, along and across: within 4 mm of I. Reported tool height over the target at first contact: mean per plan within 10 mm of N. In-air passes per placement: 0 to +1.
5. final error: +3 to +15 mm against N (crane 40.5, N 58): the block is set where the encoder believes it is.

**Accept Q** if all hold:
a. share above the middle at the reading between 0.16 and 0.84 (95 % interval of the crane's 4 of 8), low end at contact in 0.9 or more;
b. walk-off across: mean between -35 and -6 mm and nearer to -21.0 than N's; sd between slots at least 7 mm;
c. touchdown across inside its test-2 range; touchdown along falls against N, interval below 0;
d. slew part of the drift and drift along and across: change against N not above +3 mm, with and without the store top block;
e. no test-2 term that is inside in N is outside in Q, except terms whose median moves toward the field value;
f. reported height at first contact: mean per plan within 10 mm of N;
g. final error not above N by more than 5 mm; settle timeouts at most 2 more, complete walls at most 2 fewer.

Otherwise not accepted; the option stays off. Most at risk: a and g.

**Test 1** (report, no part of the accept rule): replays ej with the play, springs on, 8 placements, level entry closed, lowering in the air closed and open; bounds 5.54 / 6.46 and 11.99 / 10.74 mm. The replay's crane pose is /joint_states, so the encoder's. The play is therefore
kept on both sides: the simulated encoder is compared with the recorded one, and the loop gets the reported values. The state of the play at the start of each phase comes from the root IMU through the same play. Expected: level entry within 2 mm of ej, lowering open changed by up to 6 mm.

## Amendment 1 (2026-12-26, before any run on the new base): base = candidate v2 + `--idle-off`

**Why.** `valve_hold_protocol.md` and records `attribution/valve_hold/`: the crane switches its controller off after every move, candidate v2 holds with it on. Candidate v2's store walls sit just below a swing threshold: a 0.0002 mrad disturbance before
the first move makes 17 of 20 run out of settle time. Any option would trip it and look like an effect of the play. `feat/attr-valve-hold` (041cea9) is merged; `--valve-hold` stays off.
**Already run on plain candidate v2:** 14 walls of Q (seeds 20-24), then stopped. Only their number was looked at, no result. They are extra information, no part of the rule.
**Code:** the recovery hold after a waypoint descent now reads the reported joints, as the crane's `WaitForMoveComplete` does. Without the play they are the plant's, so nothing else changes.

**Cells**, same seeds: **A** candidate v2 + `--idle-off` (valve_hold's cell A0, reused after bit-identity on some walls; its results were known); I = A + `--in-hand-bias 0`; P = A + `--boom-play 0.012`; **Q = A + `--boom-play 0.012 --in-hand-bias 0`**.
Everywhere above, N is replaced by A. Accept rule, value and statistics unchanged.

**Known before:** cell A; the open-loop estimate from A's walls: boom above the middle at the reading in 0.54 of the set-downs (rot90 always, d45 and store 0 to 0.42), walk-off across mean -27 mm, sd between slots 12.6. With the controller off in the waits the simulated boom no longer creeps back up.

**Predictions**, Q against A, in place of 1 to 5:
1. share above the middle at the reading 0.40 to 0.75: rot90 0.8 or more, store 0.5 or less; at contact at the low end in 0.95 or more.
2. walk-off across: mean -20 to -32 mm, sd between slots 9 to 15.
3. touchdown term: across 24 to 36 mm (A 23.4), along 18 to 30 (A 30.2). P: across 30 to 42.
4. drift along and across within 5 mm of I; reported height at first contact within 10 mm of A per plan; in-air passes 0 to +1.
5. final error +3 to +15 mm.
6. first store block, height read below the waypoint (A 174 mm, crane 41 to 110; gate 200): 130 to 170 mm, because the true boom stands 0 to 12 mrad above its encoder; walls stopped at that gate: 2 to 7 of 20 (A 7).
Most at risk: g (final error) and c (along).

## Result (f796a68, cells A I P Q, 30 walls each)

**Q not accepted; `--boom-play` stays off.** Pairs with A per slot 4-5 (d45, rot90), 8-10 (store).
- Met: a (share above the middle 0.74, low end at contact 1.00); b (walk-off across -10.3 -> -25.5 mm, sd between slots 3.5 -> 11.2; crane -21.0, 21.6); touchdown across 23.9 -> 30.5, inside (field 25.6); f; g (final error +2.2 [-6.8, +10.6]; no settle timeouts; complete walls 20 -> 19).
- Missed: c, touchdown along -0.5 [-4.3, +3.2]; d, drift along +6.6 [-2.6, +14.5] and across +9.6 [+1.2, +16.3] (+0.1 and +3.1 without the store top block); e, six terms pushed out: in-air b along, c_s across, c_h along and across, drift across, corr(d, f - d).
- Predictions missed: store above the middle at the reading 0.5 / 0.67 / 1.0 instead of 0.5 or less (crane 0 of 3); drift across 11.5 above I; touchdown along 30.4 (18 to 30); in-air passes -0.2; height at the first store block 99 mm below the waypoint instead of 130 to 170 (A 169, crane 42 to 111).
- The play alone (I -> Q): touchdown across 13.6 -> 30.4, along 21.3 -> 30.5, final error +9.2 [+4.1, +13.7].
- Test 1: level entry closed 11.2 / 11.0 (outside, ej 11.3 / 10.9), lowering closed 10.5 / 4.3 (inside, 10.3 / 4.9), lowering open 17.6 / 19.4 (outside, 18.2 / 20.3). Boom joint in the open loop: 11.2 -> 1.9 mrad.
