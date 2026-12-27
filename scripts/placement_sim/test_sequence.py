from types import SimpleNamespace

import numpy as np
import pytest

sequence = pytest.importorskip("sequence")  # moves: acados, crane_planning


class Jaws:  # stub world: FK TCP at 4 m on K0 x, records a move in the jaws
    t, moved = 0.0, np.zeros(2)

    def fk_tcp(self):
        return np.array([4.0, 0.0, 2.0]), np.eye(3)

    def shift_in_jaws(self, d):
        self.moved = d


@pytest.mark.parametrize("mode", [None, "scan", "motion", "mixed"])
def test_pickup_shift_is_the_pickup_to_place_offset_change(mode):
    seq = sequence.Sequence(
        Jaws(), None, SimpleNamespace(slow_down=1, pickup_shift=mode)
    )
    seq.ev, seq.bias, seq.block = {}, np.zeros(2), "b"
    seq.shift = np.array([0.01, 0.03]) if mode else np.zeros(2)
    seq.measure = lambda *a, **k: np.array(
        [4.1, 0.0, 1.0, 0.0]
    )  # block 0.1 m radially out
    A = np.array([0.0, 5.0])
    g = seq.pickup_offset()
    seq.move_in_jaws(A)
    change = sequence.radial(A) @ seq.w.moved - (
        g - [0.1, 0.0]
    )  # lidar - FK, place - pickup
    np.testing.assert_allclose(change, seq.shift, atol=1e-12)


class Clock:  # stub world: 10 ms ticks, records the controller switches, the jaws and the lift
    def __init__(self):
        self.t, self.q, self.calls = 0.0, None, []

    def tick(self):
        self.t += 0.01

    def note(self, what):
        self.calls.append((round(self.t, 2), what))

    def controller(self, on):
        self.note("on" if on else "off")

    def release(self, *_, fade=None):
        self.note("jaws" if fade is None else f"jaws fading {fade:.2f} s")

    def block_pose(self, _):
        return None


def clocked(meas):
    options = SimpleNamespace(slow_down=1, release_seq=[], release_shift=0.0)
    seq = sequence.Sequence(Clock(), None, options)
    seq.ev, seq.block, seq.T, seq.tool_yaw = {"early": 0, "phases": []}, "b", np.zeros(3), 0.0
    seq.mv = SimpleNamespace(grip=lambda *_: "traj")
    seq.execute = lambda traj: seq.w.note("lift")
    seq.settle = lambda *_: seq.w.note("settle")
    seq.measure = lambda block, s: (seq.run(s), np.asarray(meas, float))[1]
    return seq


def test_release_seq_keeps_the_field_order():
    seq = clocked(np.zeros(4))
    seq.ev["t_lo"] = 0.0
    seq.release()
    R = sequence.RELEASE_SEQ
    lift = [(R["lift"], c) for c in ("on", "lift", "off", "settle")]
    assert seq.w.calls == [
        (R["off"], "off"), (R["act"], "on"), (R["free"], "jaws"), (R["end"], "off"), *lift
    ]


def test_release_ramp_frees_the_block_early_and_keeps_the_release_time():
    seq = clocked(np.zeros(4))
    seq.o.release_ramp, seq.ev["t_lo"] = [-0.21, 0.47], 0.0
    seq.release()
    R = sequence.RELEASE_SEQ
    assert seq.w.calls[2] == (round(R["free"] - 0.21, 2), "jaws fading 0.68 s")
    assert [c for _, c in seq.w.calls].count("jaws fading 0.68 s") == 1
    assert seq.ev["t_release"] == pytest.approx(R["free"])


@pytest.mark.parametrize("off_target", [False, True])
def test_release_seq_early_contact(off_target):
    seq = clocked([0.1 * off_target, 0.0, 0.0, 0.0])
    R, t_lo = sequence.RELEASE_SEQ, 0.04 + 0.5  # measured in hand with the controller off
    if off_target:  # SubTreeLift: activated for the loaded lift
        with pytest.raises(sequence.PlaceFailed):
            seq.early_contact()
        assert seq.w.calls == [(0.04, "off"), *[(t_lo, c) for c in ("on", "lift", "off", "settle")]]
        return
    seq.early_contact()
    at = {k: round(t_lo + v, 2) for k, v in R.items()}
    steps = [(at["act"], "on"), (at["free"], "jaws"), (at["end"], "off"), (at["lift"], "on")]
    assert seq.w.calls[:5] == [(0.04, "off"), *steps]  # no second Deactivate


def test_load_off_window_is_ten_rows_in_every_slot():
    t = np.cumsum(np.full(3000, 0.01))  # World.t: float sums, the ends of the window fall an ulp either side
    for k in range(10, 2900):
        s = sequence.load_off_rows(t, t[k])
        assert (s.start, s.stop) == (k - 5, k + 5)


def test_idle_off_waits_with_the_controller_off():
    seq = clocked(np.zeros(4))
    del seq.execute
    w, seq.o.idle_off = seq.w, True
    w.feedback = lambda: (np.zeros(5), np.zeros(5))
    w.stop = lambda: w.note("stop")
    w.go = lambda *_: (setattr(w, "track", SimpleNamespace(end=w.t + 1.0, q=np.zeros((1, 5)))), w.note("go"))
    traj = [0.0, 1.0], np.zeros((2, 8)), np.zeros((2, 8))
    seq.execute(traj)
    seq.execute(traj, SimpleNamespace(state=None, max_above=-1.0))  # waypoint descent
    assert [c for _, c in w.calls] == ["on", "go", "off", "on", "go", "off"]
    assert [t for t, _ in w.calls] == pytest.approx([0.0, 0.0, 1.0, 1.0, 1.6, 3.1], abs=0.011)  # 0.5 s of recovery
    seq.execute(traj, SimpleNamespace(state="landed", max_above=0.1))  # stroke: the release switches it
    assert [c for _, c in w.calls[-3:]] == ["on", "go", "stop"]


def crane(plan="wall_2_1_d45"):  # --crane-settings on the stub clock; requested moves in seq.asked
    seq = clocked(np.zeros(4))
    seq.o = SimpleNamespace(slow_down=1, plan=plan, crane_settings=True, idle_off=True)
    new = sequence.Sequence(seq.w, None, seq.o)
    seq.sd_fine, seq.crane = new.sd_fine, new.crane
    seq.w.carried, seq.w.fk_tcp = "b", lambda: (np.array([seq.w.t, 0.0, 2.0]), np.eye(3))
    seq.ev |= {"passes": [], "retry": "", "settle_timeouts": 0}
    seq.asked = []
    seq.mv = SimpleNamespace(grip=lambda q, xyz, yaw, phase, sd: seq.asked.append((phase, sd)) or "traj")
    del seq.measure
    return seq


def test_crane_settings_one_scan_then_the_joints():
    seq, scans = crane(), []

    def lidar(block, window):  # one ask in the jaws: the first finds nothing, the second 0.1 m off the TCP
        seq.run(window)
        scans.append(seq.w.t)
        if len(scans) == 1:
            raise sequence.PlaceFailed("no detection")
        return np.r_[seq.w.t + 0.1, 0.0, 1.0, 0.3]

    inner = seq.measure
    seq.measure = lambda block, window: lidar(block, window) if window == 0.1 else inner(block, window)
    m = seq.measure("b", 2.7)
    np.testing.assert_allclose(m, [0.2 + np.mean(0.1 * np.arange(1, 28)) + 0.1, 0.0, 1.0, 0.3], atol=1e-9)
    seq.from_joints(0.5)
    assert len(scans) == 2 and seq.w.t == pytest.approx(3.4)


@pytest.mark.parametrize("plan, fine", [("wall_2_1_d45", 0.5), ("wall_2_1_store", 1.0)])
def test_crane_settings_pace_per_leg(plan, fine):
    seq = crane(plan)
    seq.execute, seq.settle = lambda *_: None, lambda *_: True
    seq.cmds = []
    seq.descend([0, 0], 1.0)
    seq.descend([0, 0], 1.0, fine=True)
    seq.lift(loaded=True)
    seq.lift(loaded=False)
    assert seq.asked == [(1, 1), (1, fine), (4, 3.0), (4, 1.0)]


@pytest.mark.parametrize("fails", [1, 2])
def test_crane_settings_failed_approach_is_flown_once_more(fails):
    seq, flown = crane(), []
    seq.hold = seq.pickup_offset = seq.entry = lambda *_: None
    seq.stroke = lambda: "landed"
    seq.release = lambda *_: flown.append("released")

    def approach(_):
        flown.append("approach")
        if len(flown) <= fails:
            raise sequence.PlaceFailed("in-air height")
        return True

    seq.approach = approach
    if fails == 2:
        with pytest.raises(sequence.PlaceFailed):
            seq._place()
    else:
        seq._place()
    assert flown == ["approach"] * 2 + ["released"] * (fails == 1)


def test_crane_settings_load_off_counts_until_the_goal_is_reached():
    seq = crane()
    del seq.execute
    w, seq.tol = seq.w, 0.05
    w.jtc_on, w.stop = False, lambda: w.note("stop")
    w.feedback = lambda: (np.full(5, 0.1 * (w.t < 5.0)), np.zeros(5))  # on the goal from 5 s on
    w.go = lambda *_: setattr(w, "track", SimpleNamespace(end=w.t + 1.0, q=np.zeros((1, 5))))
    traj = [0.0, 1.0], np.zeros((2, 8)), np.zeros((2, 8))
    seq.execute(traj)
    assert [c for _, c in w.calls] == ["on", "off"] and w.calls[-1][0] == pytest.approx(5.2, abs=0.02)
    w.t, w.calls = 0.0, []

    class Watch:
        max_above = -1.0
        state = property(lambda _: "early" if w.t > 4.5 else None)  # plan done at 3.8

    assert seq.execute(traj, Watch()) == "early"
    assert [c for _, c in w.calls] == ["on", "stop"] and w.calls[-1][0] == pytest.approx(4.5, abs=0.02)
    w.t, w.feedback = 0.0, lambda: (np.full(5, 0.1), np.zeros(5))
    with pytest.raises(sequence.PlaceFailed):
        seq.execute(traj)


@pytest.mark.parametrize("statics, rise", [(None, 0.0), ({"in_jaw_lidar_height_error_m": 0.026}, 0.010)])
def test_statics_raise_only_a_lidar_reading_in_the_jaws(statics, rise):
    """Every reading in the truck's frame (stub: 10 mm up), the height error only on the block in the jaws."""
    seen = {}

    def lidar(w, block, cs, mount):
        seen.update(cs["priors"])
        return np.array([4.0, 0.0, 1.0, 0.0])

    w = Clock()
    w.carried, w.crane_state = "b", dict
    w.fk_tcp = lambda: (np.array([4.0, 0.0, 2.0]), np.eye(3))
    w.to_truck = lambda p, back=False: p + [0.0, 0.0, -0.010 if back else 0.010, 0.0]
    w.perception = SimpleNamespace(measure_block=lidar)
    seq = sequence.Sequence(w, None, SimpleNamespace(slow_down=1, plan="p", measure="absolute", mount="column", statics=statics))
    seq.bias, seq.ref = np.zeros(2), None
    jaws = 0.026 if statics else 0.0
    z = lambda *a, **k: seq.measure(*a, **k)[2] - 1.0  # noqa: E731
    assert z("b", 0.3) == pytest.approx(rise + jaws)
    assert seen["b"][2] == pytest.approx(2.0 + sequence.GRIP_Z - rise)  # prior back into the scan's frame
    assert z("b", 0.3, ground=True) == pytest.approx(rise)  # stands for the reading before the lift
    assert z("c", 0.3) == pytest.approx(rise)  # neighbour
    w.carried = None
    assert z("b", 0.3) == pytest.approx(rise)  # set down


@pytest.mark.parametrize("let_go, strokes, end", [(1, ["early"], "release"), (2, ["early", "early"], "release"), (2, ["landed"], "release"), (None, ["early", "early"], "stroke early")])
def test_gate_as_field_goes_on_at_the_cranes_stroke(let_go, strokes, end):
    field = {} if let_go is None else {"c0_b0": let_go}
    seq = sequence.Sequence(Clock(), None, SimpleNamespace(slow_down=1, plan="p", crane_settings=True, gate_as_field=field))
    seq.ev, seq.slot, seq.hold, states, done = {"early": 0, "phases": [], "gate": [], "went_on": 0}, "c0_b0", None, iter(strokes), []
    seq.pickup_offset, seq.approach, seq.entry, seq.lift = lambda: None, lambda g: True, lambda: None, lambda **k: None
    seq.stroke = lambda: (seq.ev["gate"].append(s := next(states)), s)[1]
    seq.release = lambda hold: done.append("release")
    if end == "release":
        seq._place()
        assert done == ["release"] and seq.ev["went_on"] == (strokes[-1] == "early")
    else:
        with pytest.raises(sequence.PlaceFailed, match=end):
            seq._place()
    assert seq.ev["gate"] == strokes


def test_trim_slew_holds_the_last_goal_until_the_encoder_is_there():
    w, seq = Clock(), None
    w.track, w.slew, goal = SimpleNamespace(q=np.array([[0.1, 1.0, 0.2, 0.9, 0.0]])), 0.104, 0.1
    w.jtc_on = False
    w.feedback = lambda: (np.array([w.slew, 1.0, 0.2, 0.9, 0.0]), np.zeros(5))
    tick, on = w.tick, []

    def creep():
        tick()
        if on and on[-1]:
            assert w.track.q[-1][0] == goal
            w.slew -= 2e-5  # 2 mrad/s

    w.tick, w.controller = creep, lambda x: on.append(x)
    seq = sequence.Sequence(w, None, SimpleNamespace(slow_down=1, plan="p", lever=["slew-trim"]))
    seq.ev, seq.settle = {}, lambda *a: None
    seq.trim_slew()
    first, last, took = seq.ev["trim"][0]
    assert first == pytest.approx(4e-3) and abs(last) <= 1e-3 and took == pytest.approx(1.8, abs=0.05) and on == [True, False]
