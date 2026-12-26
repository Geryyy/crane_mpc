# Loaded lowering of the boom refitted on the true boom, 18 Nov (protocol, before any wall run with it)

Measurement and scripts: `records/analysis_2026-11-18/attribution/boom_lowering/`. 18 Nov only. No code change: the new values go through the existing `--act-params`; without them every run is the present one, bit for bit.

**Why.** On the same recorded lowerings the simulated boom runs further past its reference than the crane's: 21.8 mrad without play, 23.3 with, crane 12.6 [12.2, 12.8] (five first descents, reported boom). The present law (`descent`) was fitted on the encoder, which starts late because of the 12 mrad play.

**Plant or controller.** The crane's recorded boom command, given to the simulated boom, makes it run past by 26.9 mrad (with play): the extra is all in the boom, the simulated command takes 3.6 back. In the short corrections 3.2 of 4.3 mrad are the boom, 1.0 the command. One controller difference is real: the crane ran the boom's integral gain at 0.05,
the simulation has 0.1. It is worth 0 to 0.5 mrad in descents and corrections and -3 in transfers. It is **not** part of this option and not in the fit, which uses the crane's own command.

**Fit.** 42 stretches of 5 recordings: every loaded lowering from the lift to first contact (6 transfers, 5 first descents, 12 entries, 8 corrections, 11 set-down strokes). Full simulation at the crane's recorded boom command against the crane's true boom (root IMU id12 less truck tilt), path error, the five kinds weighted alike.
Forms compared by that error with each recording left out, mrad (present law 5.20): **one line with the present slope, no extra lag, offset fitted 4.08**; slope, offset and lag 4.11; crawl and slope above it apart 4.24; crawl kept, slope above it and lag 4.42; crawl line at every speed, lag fitted 4.43. With the form chosen anew without each recording: the same form 5 of 5, 4.08.

| | present | new | 95 % over recordings and stretches | one recording left out |
|---|---|---|---|---|
| slope of boom speed on command | 1.1 below 10 mrad/s, gain table above (1.6 to 1.25) | 1.1 at every speed, not fitted | | |
| offset | 5.0 mrad/s below 10 mrad/s | **4.3 mrad/s** at every speed | [4.0, 4.6] | 4.2 to 4.4 |
| extra lag | 0.21 s | **0** | (fitted with the rest: 0.016 [0, 0.046]) | |

One fitted number. The gain table and the extra lag go; 0.09 s dead time and C3 stay. **The crawl changes by -0.7 mrad/s** (7.05 instead of 7.75 mrad/s at a command of -2.5). The set-down strokes alone want this too, but not strongly: left-out path error 3.19 -> 2.32 mrad, better in 4 of 5 recordings and 7 of 11 strokes; the offset 5.0 is excluded only with the slope held at 1.1.
At first contact the simulated boom, at the crane's command, then stands 3.7 mrad above the crane's instead of 0.6 below it.
The lag acted on every boom motion. At the crane's command loaded lifts get slightly worse without it (path error 4.1 -> 5.6 mrad, n 10), empty lifts slightly better, empty lowerings worse (22 -> 30, already far off).

**Value: `--act-params` key `"descent": {"crawl": 1.0, "slope": 1.1, "offset": 0.0043, "lag_s": 1e-6}`** (`crawl` 1.0 rad/s: the line holds for every command). One value, one run.

**Cells**, seeds 20-24 (three plans) and store seeds 25-39: **A** candidate v2 + `--idle-off` (boom_play's cell A, reused after bit-identity on some walls); **L** = A with the new values. This decides.
Then, deciding nothing: **K** all measured effects (records `combined/`) and **KL** = K with the new values.
Statistics as in `boom_play_protocol.md`: field slots only, pairs by plan, slot and seed, slot mean squares averaged, 95 % over seeds (one draw for all plans); changes also without the store top block.

**Known before:** A, K and all their results; the swap "extra lag off" on K (records `block_height/`: boom high at the reading 27 -> 17 of 30, touchdown along -6 [-12, 0], final error in store +11 [+1, +25]); rule a's numbers below, also for the forms not taken (first descents 13.8 to 16.1 in A). The form was taken by the left-out path error, not by them.
The crane's own moves in a chain with the new values (`chain.py`): first descents run past by 12.5 to 16.2 mrad, corrections by -0.4 to 7.9; same half of the play at the reading in 14 of 17 (K 15). No wall and no test-1 replay with the new values.

**Accept L** if all hold:
a. overshoot of the reported boom in closed loop on stretches whose recording was left out of the fit: for first descents and for corrections, in both A and K, the mean lies in the crane's 95 % interval or its distance to it is at most half of the present one; and in K the true boom's path in the first descents comes nearer to the crane's.
   Computed before this protocol was written, so it is a check, not a blind test. First descents A 21.8 -> 12.8, K 23.3 -> 13.9, crane 12.6 [12.2, 12.8]; corrections A 8.1 -> 5.7, K 6.6 -> 3.3, crane 2.3 [0.5, 4.0]; true boom in K 6.8 -> 3.5 mrad. Met.
b. test-1 replays (springs on, 8 placements; level entry closed, lowering in the air closed and open): no RMS, along or across, more than 1.0 mm above the present one, without play and with it.
c. set-down drift along, across and its slew part: change against A not above +3 mm, with and without the store top block;
d. touchdown term along: not above +3 mm, with and without the store top block;
e. no test-2 term that is inside in A is outside in L, except terms whose median moves toward the field value; no term already outside moves away from the field by more than 3 mm;
f. final error: not above +5 mm;
g. settle waits run out at most 2 more, complete walls at most 2 fewer;
h. reported height at first contact: mean per plan within 10 mm of A.
Otherwise not accepted; the present values stay. Reported with it: final error of the store plan alone, placements lost and gained per slot.

**Predictions**, L against A:
1. first descents in the walls: reported boom past its reference by 12 to 15 mrad (A about 22).
2. test 1: level entry within 1 mm; lowering in the air closed within 1 mm; open up to 5 mm better along or across, because the simulated boom sank too fast there.
3. drift along and across within 4 mm, slew part within 2; touchdown along -6 to +2, across within 4.
4. final error -4 to +8 mm; complete walls 17 to 23 of 30; no settle wait runs out.
5. reported height at first contact within 6 mm.
6. KL against K: boom at the upper end at the store readings 0.2 to 0.7 at the first block (K 0.94), 0 to 0.3 at the second (0.88), 0.1 to 0.6 at the top (0.83), crane 0 of 3; rot90 stays high; touchdown along lower by 4 to 14 mm; test-2 terms outside 6 to 10 of 16 (K 9).
Most at risk: f, then b.

Referee: ChatGPT (gpt-6.3-astra), one round before this version. Taken up: no extra lag and offset alone as a form, form chosen inside the folds, the crawl's offset not called excluded, lifts and empty moves, chained moves, true boom in rule a, limits for contact height and for terms already outside.

## Result (c26af70 with the new values, cells L and KL, 30 walls each)

**L not accepted; the present values stay.** Pairs with A per slot 5 (d45, rot90), 10 / 9 / 5 (store).
- Met: a (above; in the walls first descents run past by 21.3 -> 12.6 mrad, crane 12.6); b (largest change +0.7 mm, with and without play); c (drift along -5.5 [-9.7, -1.4], across -2.4 [-6.9, +2.2], slew part -0.3; at most +0.3 without the store top block); d (-0.3 [-1.8, +1.4]);
  g (no settle wait runs out; complete walls 20 -> 18); h (+2.1 / 0.0 / -3.2 mm).
- Missed: e, in-air hang across 8.1 -> 10.6 mm, range [6.9, 15.7], field 6.6; f, final error +5.4 [-7.4, +15.9] (limit +5; store alone +4.3 [-26, +26]). Both by little and both mostly from the first block of a wall; one pair left out moves f between +3.0 and +8.1.
- KL against K (decides nothing): boom high at the store readings 0.94 / 0.88 / 0.83 -> 0.86 / 0.15 / 0.36 (crane 0 of 3); terms outside 9 -> 7 of 16; touchdown along -3.4 [-5.9, -1.3]; drift across -4.0 [-7.5, -0.6]; final error +4.1 [-3.9, +11.5]; first store block stopped by a final in-air miss in 6 walls (K 1).
- Predictions missed: drift along beyond -4; KL's first store block 0.86 instead of 0.2 to 0.7, touchdown along -3.4 instead of -4 to -14.
