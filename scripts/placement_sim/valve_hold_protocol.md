# Controller off between moves, and the hold of a closed valve (18 Nov; protocol, before the options and any run with them)

Diagnosis, measurement and scripts: `records/analysis_2026-11-18/attribution/valve_hold/`. 18 Nov only. One referee round (ChatGPT) before this text.

**Known.** The swing at the first store block is fed by the arm's position loop on the soft actuator while the controller holds a standing reference. The crane does not do that: its tree switches the
controller off after every move and waits with all setpoints 0. The simulation leaves it on. Without that, no valve ever closes in a simulated wall before the set-down, so a closed-valve hold alone cannot act there.
On the crane no setpoint is 0 during the set-down push and the jaws' opening, so the closed-valve hold cannot explain those two mismatches directly.
Seen before this text: swaps on the first store block only (seeds 22, 26, 33, 37; controller off: swing before the lowering 272 / 266 / 75 / 17 -> 6 / 49 / 15 / 7 mrad), kicks at fixed poses. No drift, touchdown, final-error or
test-2 number of any cell below, and no replay with a stiffness.

**Options, both off by default**
- A `--idle-off`: the crane's order (tree fcb6834, not fitted). Controller off from the start of a place; on before every move; after a waypoint descent the PI recovery hold (boom and arm within 5 mrad, telescope 20 mm, those three
  below 10 mrad/s, for 0.5 s, at most 10 s), after other moves at once; then off, and the settle wait and the measurement with it off. Set-down stroke and `--release-seq` unchanged.
- B `--valve-hold S S S S S`: C3 stiffness x S on an axis while its setpoint behind the dead time is exactly 0. **Values 8.2 3.3 8 1 1.** Source: joint travel per pressure torque with setpoint 0, 132 windows: slew 0.38 [0.26, 0.62] mrad per
  kN m (C3 3.13), boom 0.165 [0.11, 0.23] (0.55); arm: no travel seen, x8 from the largest wrong-sign reading over recordings (0.22; C3 1.73), a scenario, not a measured value; telescope and rotator not identified, left at 1.
  Handover: C3 is a rate law, force rate = k (flow - joint rate), so changing k at closing and opening leaves the force where it is. No restart, no force moved between a friction and the spring; that restart was in `--slew-hold`.
  In the release window the shut-valve value replaces `--hold-k-scale`'s, which stays for the time the controller is on.

**Cells**, each x block offset (`--in-hand-offset`) off / on; three plans, seeds 20-24, plus store seeds 25-39; paired by plan, slot, seed:
N, O (exist: neither option); B0, BO (B alone, the hold off / on table asked for; negative control); A0, AO; AB0, ABO.
Statistics as `in_hand_protocol.md`: field slots, slot mean squares averaged over slots, bootstrap over seeds (one draw for all plans), pairs per slot, every result with and without the store top block.
Replays (test 1): level entry closed, lowering in the air closed and open, springs on, with B; the replay already follows the recorded controller activity, so A does not apply. Bounds 5.54 / 6.46 and 11.99 / 10.74 mm.

**Predictions**
1. B alone changes nothing before the first load-off (rows equal), and the settle timeouts of O stay.
2. A removes them: AO at most 2 (O: 28). First store block, tip swing over the last 6 s before the set-down stroke: below 60 mrad peak to peak in at least 18 of 20 walls.
3. Drift along: AO and ABO below O; not above N by more than 3 mm.
4. A leaves more slew error at the start of the lowering than N (nothing trims it while waiting).
5. Replays with B: the slew's range after its last closing falls from 3.7 mrad to 0.3-1.1 (crane 0.55); level entry falls on both axes, not into the bound along; lowering within +-1.5 mm.
6. Release twist per kN m and set-down push (arm travel past its reference) do not move toward the crane by B: change below 5 % of the gap.

**Rules.** The unit of the decision is the combination, judged against N; single options may fail on their own. Tried in this fixed order, the first that meets all rules is recommended: ABO, AO, AB0, A0.
a. settle timeouts not more than 2 above N; complete walls not more than 2 below N.
b. drift along and slew part of the drift: change not above +3 mm, with and without the store top block.
c. touchdown along: change not above +3 mm.
d. no test-2 term that is inside in N is outside, except terms whose median moves toward the field.
e. final error: change not above +5 mm.
f. with B only: replays, level entry lower on both axes and lowering in the air (closed, open) not above +1.0 mm on either axis; and the verdict of a-e stays the same with the arm at x30.
Also for any offset cell: rule a of `in_hand_protocol.md` (store hang +2 to +10 mrad against its centred partner, sd within a slot 8 to 14 mrad, in-hand reading 17 to 27 mm) is reported, not used.
If none passes: both options stay off, the cause stands. If A0 fails only by terms that A makes worse while it copies the crane's software, that is reported as another model error laid open, and left to the lead.
Sensitivity (report only): B at the low ends of the estimates (2.7 1 3 1 1), on the replays.

## Result (762bd0f; field slots, bootstrap over seeds)

Recommended by the order above: **A0, `--idle-off` alone**. ABO, AO and AB0 miss rules; `--valve-hold` stays off.
- A0 against N: settle timeouts 0 -> 0, complete walls 19 -> 20 of 30, drift along -0.2 [-5.8, +5.3] mm, its slew part -0.5, touchdown along +1.0, final error +1.4 [-5.3, +9.7], no term pushed out (3 outside, the same).
  7 of 20 store walls now stop at the first block's height gate (0 before).
- AO: timeouts 28 (O) -> 0, drift 60 -> 37 mm; in-air hang along pushed out, final error +5.0 mm without the store top block, +68 with it (one block fell).
- B: replays, lowering in the air closed +3.0 / +3.0 mm (limit +1.0), level entry -0.8 / -2.9; slew range after the last closing 3.35 -> 0.46 mrad. AB0, ABO: slew part of the drift +3.8 mm without the store top block. The arm x30 wall check was not run.
- Prediction 1 missed: B alone brings 46 timeouts with centred blocks (N 0). It acts for 0.1 s at rest at the start; N's store walls share one transfer just below the swing threshold.
