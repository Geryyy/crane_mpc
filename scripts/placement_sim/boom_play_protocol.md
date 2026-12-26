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
