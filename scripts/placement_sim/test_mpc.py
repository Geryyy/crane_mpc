import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("run_wall")
import mpc  # noqa: E402
import world as W  # noqa: E402
from moves import Moves  # noqa: E402
from sequence import WAIT_S, Sequence  # noqa: E402
from test_changes import crane, run_wall  # noqa: E402


def test_sway_reading_is_late_held_and_carries_the_gyros_zero():
    s, ramp = mpc.Sway(np.random.default_rng(0), 1.0), lambda k: np.array([1.0, 2.0]) * k
    s.start(ramp(0), ramp(0) + 0.0)
    q, dq = np.empty((3000, 2)), np.empty((3000, 2))
    for k in range(3000):
        s.tick(ramp(k + 1), np.zeros(2))
        q[k], dq[k] = s.q, s.dq
    late = np.round((ramp(np.arange(1, 3001)[:, None]) - q)[10:, 0], 1)
    assert set(late) == {4.0, 5.0} and np.mean(late == 4.0) == pytest.approx(2 / 3, abs=0.01)
    np.testing.assert_allclose(dq[10:].mean(axis=0), s.BIAS, atol=3e-4)


def test_mpc_takes_the_transfer_holds_through_the_settle_wait_and_lets_go(monkeypatch):
    w = crane("mpc-transfer")
    seq = Sequence(w, Moves(w.options), w.options)
    w.mpc, seq.ev, seq.tol = mpc.Mpc(w.options, seq.mv), {"settle_timeouts": 0}, 0.05
    seq.told = w.model.body_ipos[w.mount].copy()
    goal = w.fk_tcp()[0] - [0.0, 0.0, W.GRIP_Z] + [-1.0, 2.0, 0.0]
    t0, first, on = w.t, len(w.log), []
    tick = w.tick
    monkeypatch.setattr(w, "tick", lambda: (on.append(w.mpc.on), tick()))
    seq.transfer(seq.mv.a2b(w.q, w.plant.dq[[4, 5]], goal, 0.0, seq.told))
    move, wait = seq.ev["transfers"][0], int(round(WAIT_S / 0.01))
    assert not any(on[:wait]) and all(on[wait:])  # to the last tick of the settle wait
    assert move["settled"] and move["t1"] >= move["end"] and not w.mpc.on and not w.jtc_on
    assert move["mpc"]["solves"] > 20 and not any(v for k, v in move["mpc"].items() if k != "solves")
    np.testing.assert_allclose(w.feedback()[0], w.track.q[-1], atol=0.05)
    rows, _ = mpc.transfers(seq.ev, w.log[first:], W.LOG, seq.mv.model, W.MASS)
    assert rows[0]["t_plan_end_s"] == pytest.approx(move["end"] - t0) and max(rows[0]["sway_peak"]) < 0.3
