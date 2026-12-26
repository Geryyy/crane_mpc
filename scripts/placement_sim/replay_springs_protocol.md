# Test-1 replay with the spring joints (protocol, 2026-12-26, before the code and any run)

Test 1 (records attribution `test1_v2`, `FREEZE.md`) cannot score a spring version of the simulation:
`replay.build` has no spring joints. This branch adds them to the replay plant, off by default.

## Change

- `replay.build(options, payload, sprung=False)`. With `sprung`, the plant gets `springs.add`'s four hinges
  on the crane spec, and `plant.springs = springs.Springs(plant)` is made before the payload goes on, so the
  springs see the crane's own weight only, as in `world.World`, whose mount is empty at construction.
  Without `sprung`, no line runs differently; `world.py` is not touched.
- `replay.seat(plant, q)` follows `world._seed`: springs settled at q, pendulum at its hang, twice, then
  settled again.
- Test-1 harness (records `attribution/test1_springs/`: copies of test1_v2 `v2lib.py` and `replay_field.py`,
  with the scoring unchanged):
  - at the calm moment, `seat` replaces `passive.hang`;
  - at the release, `springs.settle()` at the released state;
  - `springs.update()` before every `plant.drive` (`world.tick`'s order, once per 10 ms tick);
  - the pendulum's start hang is the sprung hang at the recorded pose.

  The scoring FK (`v2lib.Block`) stays rigid. The pivot is the encoder pivot on both sides.
- Release: no replayed phase contains one. Phases end at first contact at the latest (bounds[4] =
  t_contact). The jaws open about 3 s after load-off, after the segment end (load-off + 2 s). The payload
  is 880 kg in all four phases. `--release-seq` and `--release-ramp` do not enter.

## Checks before any scoring (a failure stops the scoring)

- (a) **Springs off equals the current replay, bit for bit.** Frozen test1_v2 `v2lib.py` and
  `replay_field.py` (md5 in FREEZE.md) on 175ba31, against the new harness on this branch. Configs c3,
  mech and slewq; the 8 stems of 18 Nov; all hangs, loops and phases. Every csv field must be equal as
  text. Report only: ej_off against slewq on this branch; each against the stored test1_v2 rows.
- (b) **Springs on, replay equals world.**
  - One 18 Nov state: q at the start of lowering in the air of one stem, payload 880 kg, that stem's
    recorded truck tilt in both. `world.World.attach` (that is, `_seed`) against `replay.build(sprung)` plus
    `seat`. Spring angles and hang must agree within 1e-9 rad.
  - Then 3 s of one command sequence: `world.tick`'s output on a short slew and boom move, fed open loop to
    the replay plant, with `springs.update` before each drive. Spring angles, joints and pendulum must
    agree within 1e-6 rad over the run.
- (c) **Tests.** The placement_sim tests pass on cds-ebc (r1224_relseq env).

## Configs (both on this branch)

- **ej:** the plant flags of elastic_joints cell E2 (cds-ebc `~/cbs_attr_replay/ej/runs/E2/flags.txt`,
  read by the replay's parser), plus:
  - `--truck-tilt`: the recorded tilt, as in every mech-family config of test 1;
  - S1's lost-motion start, as for slewq.

  Dropped, because they act only in the wall run: perception, elastic, grasp, in-hand, jaw occlusion, static
  truck tilt, release-along, release-seq, release-ramp, pickup-shift, trace.
- **ej_off:** ej without `--elastic-joints`.

## Scoring: the frozen test1_v2 method, nothing changed

- Restart at 5 mrad/s and 5 s.
- Hangs pas, pas_k0 and pas_k16; open and closed loop.
- Verdict on the pivot in the 4 testable cells of `test1_v2/out/testable_pivot.csv`, with
  `out/bounds.csv` (md5 as in FREEZE.md).
- Pass: both axes at most the bound, and not above c3 on the same loop. c3 is the stored test1_v2 rows if
  (a) shows that c3 on this branch reproduces them; otherwise c3 is rerun here.
- `score_pivot.py`'s functions are reused, not rewritten.
- Report only:
  - ej - ej_off, paired per cell (bootstrap over placements, 5000, seed 0);
  - pass share under resampling;
  - hang scale 0 and 1.6;
  - each config's own restart floor on the 4 cells (`--twin`, no field data).

## Order

1. 18 Nov: ej and ej_off, scored once.
2. 16 Nov: one look, entered in `test1_springs/look16.log` before it is made. ej and ej_off on the 11 stems
   of 16 Nov (field and twin). One testable cell (lowering in the air, closed loop); the other cells are
   report only.

## Amendment 1 (2026-12-26, before any scoring run; user decision)

The work focuses on the 18 Nov data. The 16 Nov look is dropped: test 1 is scored on 18 Nov only, 3
testable cells. No 16 Nov stem is run, field or twin, and 16 Nov is reported as not looked at.
Everything else is unchanged.
