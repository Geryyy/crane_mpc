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
    w.plant = SimpleNamespace(q=np.zeros(8), dq=np.zeros(8))
    w.stop = lambda: w.note("stop")
    w.go = lambda *_: (setattr(w, "track", SimpleNamespace(end=w.t + 1.0, q=np.zeros((1, 5)))), w.note("go"))
    traj = [0.0, 1.0], np.zeros((2, 8)), np.zeros((2, 8))
    seq.execute(traj)
    seq.execute(traj, SimpleNamespace(state=None, max_above=-1.0))  # waypoint descent
    assert [c for _, c in w.calls] == ["on", "go", "off", "on", "go", "off"]
    assert [t for t, _ in w.calls] == pytest.approx([0.0, 0.0, 1.0, 1.0, 1.6, 3.1], abs=0.011)  # 0.5 s of recovery
    seq.execute(traj, SimpleNamespace(state="landed", max_above=0.1))  # stroke: the release switches it
    assert [c for _, c in w.calls[-3:]] == ["on", "go", "stop"]
