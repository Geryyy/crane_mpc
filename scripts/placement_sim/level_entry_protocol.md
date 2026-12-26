# Level entry: slew hold at closed valve, and a 5-parameter slew fit on the replays

Committed 2026-12-26, before the option is written and before any replay with it or any fit. 18 Nov only; no 16 Nov
look. `~/Documents/records_mpc` and `~/Documents/control_recordings` not opened. Test 2 is never a fit target.

## Seen before this commit (outer repo, `attribution/level_entry/`)

Replay: test1_springs harness, 8 wall placements of 4 recordings, tree b2f62ff, closed loop. Base = `ej`
(E2's plant flags, springs on), the plant of candidate v2 (its `--hold-k-scale` and `--grip-ik` act only at the
release and in the stroke's IK).
- `out/check.csv`: c3, ej, ej_off reproduce the stored test-1 rows.
- `out/layers.csv`: the level-entry excess over c3 is in the slew (end error 2.57 against 1.86 mrad RMS). No single
  layer switched off brings it to c3: hysteresis, dead time, lag, start state, springs, tilt, descent law, map, delay
  and stick move the RMS by at most 1.7 mm per axis; without the lost motion it is 23.6 / 35.8 mm.
- `out/stops.txt`: the slew valve closes 2.7-3.3 s before the end of level entry in all 8. Slew error at the closing:
  ej 1.35, c3 2.81 mrad RMS. Gained after it: ej 2.25, c3 2.00. From 0.5 s after the closing the simulated slew still
  moves 3.7 mrad (ej) and 4.5 (c3), the crane's 0.55 (RMS range).
- `out/closed_valve.txt`: in closed-valve windows the crane's encoder stands (sd about 0.06 mrad in most, torque sd
  below 0.01 kN m) while the simulated slew swings by 0.2-8 mrad.
- `out/perturb.txt`: start-state uncertainty (encoder 0.06 mrad, 0.5 bar, pendulum 1 mrad and 2 mrad/s) moves the
  level-entry end by 0.6 / 0.5 mm (sd). The miss is above that.
Reading: C3 lets the slew joint swing on its force spring (3.19e5 N m/rad) when the valve is shut; the crane's column
stands. The plain model's lower end error comes from errors at the closing and after it that partly cancel.

## Option (off by default): `--slew-hold F`

While the chain's delayed slew setpoint is exactly 0, the slew joint carries a Coulomb friction of half width F, N m
(MuJoCo `frictionloss`, as `--slew-ring` sets it up); 0 otherwise. When the setpoint opens again, C3's slew force
starts from the plant's hold force (`h_eff`), because the pressure inside the friction band is already the chain's
lost-motion state. The valve-open plant is unchanged.
**Value 1604 N m:** half width 12.63 bar [11.88, 13.37] x 127 N m/bar, slew running friction with the block carried,
18 Nov, 99 episodes (`slew_s3/`, `out/ring_fit.txt`). Not fitted here.

Hold rule (unfitted `ejh` = ej + `--slew-hold 1604` against ej, one run): accepted if level entry is lower on both
axes, lowering in the air is at most 1.0 mm higher on either axis, and the simulated slew's range from 0.5 s after the
closing is at most 1.1 mrad RMS (twice the crane's). Predicted level entry: 6-8 mm on each axis.

## Fit

At most these 5, all on the slew; the other axes contribute little (`layers.csv`: boom 2.6 mrad and telescope 1.9 mm,
2-3 mm at the pivot each).

| parameter | unfitted | bounds | source of the bounds |
|---|---|---|---|
| hold half width F, N m | 1604 | 800 .. 2400 | empty-boom 95 % low end 6.2 bar (787) .. 1.5 x the loaded value |
| oil compliance, mrad/bar; lost motion per side = 12.42 bar x it | 0.297 | 0.11 .. 0.352 | `slew/`: within-episode 0.107-0.111 .. registered estimator's upper 95 % |
| valve flow, + side, factor on the knots at setpoint 2.9593 .. 17.0 | 1 | 0.5 .. 1.3 | + step flow 3.04 [2.92, 3.32] at compliance 0.31, lower with a smaller compliance; column speed 0.92 |
| valve flow, - side, factor on the knots at 6.9828 .. 18.1215 | 1 | 0.4 .. 1.45 | - step flow 0.5 .. 1.8 mrad/s over compliance 0.11 .. 0.45 |
| chain dead time, s | 0.10 | 0.05 .. 0.15 | measured 0.205-0.22 s setpoint to first pressure change against 0.18 s in the chain at 0.10 |

The factor multiplies the flow knots in that setpoint range; the curve is then made non-decreasing (running maximum).

**Objective** J, closed loop, pivot, per placement set: sum over axis (along, across) of
(RMS level entry / bound)^2 + (RMS lowering / bound)^2 + (RMS transfer end / RMS transfer end of ej over all 8)^2.
Bounds: 5.54 / 6.46 and 11.99 / 10.74 mm. The transfer has no bound (it feeds no stage), so it counts against the
unfitted plant. The in-air correction is reported, not fitted (not testable). A failed replay scores 1e6.

**Search.** Optuna 5.1.0 on cds-ebc (`~/cbs_optuna/.venv`), replays in a subprocess with the sim's Python. 64 shared
start points: the unfitted point + 63 Sobol points (seed 0), each scored on all 8 placements. Then 5 studies (4 with
one recording left out, 1 on all) of 60 TPE trials each (multivariate, seeds 1-5). Every trial is scored on all 8
placements; a study sees only its own training placements. Fold result = the lowest training J in the whole pool of
364 trials. No further trials after a look at the out-of-recording scores.

**Acceptance**, all three:
1. Out of recording (each placement scored with the parameters fitted without its recording): J at most 0.9 x the
   lower of J(ej) and J(ejh), and lower than it in at least 3 of the 4 recordings.
2. Level entry and lowering, out of recording: no axis more than 1.0 mm above the better of ej and ejh.
3. Stable: over the 4 folds each parameter's range is at most a third of its bounds' width.
Otherwise: no fit is justified. The hold option then stands or falls by its own rule.

## Wall check

Run once if the fit or the hold option is accepted: 15 walls (three plans, seeds 20-24), cds-ebc
`cand2/flags_18.txt` + the accepted parameters, paired with the same walls of cell `cand2/runs/V2`. Reported: slew-stop
part, final error, along / across RMS, paired 95 % bootstrap over walls. No choice is made on it.

## Results of the first run, and amendment 1 (2026-12-26, before the second fit)

Hold rule: level entry 11.3 / 10.9 -> 8.6 / 7.4 mm, range after the closing 0.84 mrad, lowering 10.3 / 4.9 -> 12.5 / 7.8:
**not accepted** (lowering above + 1.0 mm). Fit: J out of recording 5.14 (limit 6.68), 3 of 4 recordings, largest rise
-0.2 mm, parameter range 0.71 of the bounds: **not accepted** (rule 3). Both verdicts stand.

Three faults in the fit, found afterwards (the second and third by the ChatGPT referee):
1. The fold result was taken from the whole pool, so trials proposed by studies that had seen the left-out recording
   competed. With own trials only, J out of recording is 7.46 against 7.42 for the unfitted hold.
2. The transfer term was normalised by ej's transfer error over all 8 placements, the left-out ones included.
3. The start of the slew's lost motion from the recorded pressure kept the unfitted oil compliance.

**Amendment: the fit is repeated once** with these corrected: a fold uses only the 64 start points and its own study's 60
trials; its transfer term is normalised by ej over its training placements; the start uses the fitted compliance.
Parameters, bounds, budget, seeds and the three acceptance rules (scored with ej's transfer over all 8) are unchanged.
This is a second look at the same 8 placements: an acceptance would be reported as such. No third fit.

## Result of the second fit (2026-12-26)

J out of recording 6.53 (limit 6.70), lower in 2 of 4 recordings; largest rise +2.1 mm (lowering, across); parameter range
up to 0.98 of the bounds (dead time). All three rules missed: **no fit is justified**. No wall check (nothing accepted).
Report only, controls of the hold: friction only from the last closing before the phase end gives level entry 8.1 / 7.3 mm.
