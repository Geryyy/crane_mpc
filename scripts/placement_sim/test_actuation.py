import argparse
import json
import os

import numpy as np
import pytest

actuation = pytest.importorskip("actuation")


class Inner:
    def reset(self, tau, u):
        pass


@pytest.mark.parametrize("direction", (1, -1))
def test_hysteresis_closes_per_direction(direction):
    parser = argparse.ArgumentParser()
    actuation.add_arguments(parser)
    chain = actuation.Chain(Inner(), parser.parse_args(["--act-chain", "--chain-hyst", "0.5,1"]),
                            0.01)
    chain.sp = lambda u: u  # set velocity straight in
    side = int(direction < 0)
    ramp = np.r_[np.linspace(0.0, 0.03, 300), np.linspace(0.03, 0.0, 3000)]  # falling 1 sp/s
    v = np.array([chain.command(direction * x * np.eye(5)[0])[0] for x in ramp]) * direction
    closed = ramp[300 + np.argmax(v[300:] < actuation.EDGE_V)]
    expected = chain.edge[0, side] - (0.5, 7.0)[side] * 1e-3  # 0.5 x 1, 1 x 7 sp
    assert closed == pytest.approx(expected, abs=0.4e-3)  # dead time + lag: 0.2 sp


class C3:  # stub: delivers the command it gets
    fit = argparse.Namespace(dead_time_s=0.06)
    _k = np.full(5, 100.0)

    def reset(self, tau, u):
        self.tau = np.zeros(5) if tau is None else np.array(tau, float)

    def step(self, u, dq):
        return u


def built(*flags, plant=None):
    parser = argparse.ArgumentParser()
    actuation.add_arguments(parser)
    parser.add_argument("--dead-time", type=float, default=None)
    return actuation.wrap(C3(), parser.parse_args(list(flags)), 0.01, plant=plant)


def test_creep_rides_on_plain_c3():
    plant = built("--chain-creep", "--act-params", '{"chain_creep": {"sw": [0.001, 0]}}')
    lowering, lifting = np.array([0.0005, -0.01, 0, 0, 0]), np.array([0.0005, 0.01, 0, 0, 0])
    assert plant.step(lowering, None)[0] == pytest.approx(0.0015)
    assert plant.step(lifting, None)[0] == 0.0005


def test_telescope_lost_motion_taken_up_at_each_reversal(tmp_path):
    file = tmp_path / "t.json"
    file.write_text(json.dumps(dict(positive=[1.0] * 11, negative=[2.0] * 11, pull_in_m=0.006, push_out_m=0.002)))
    plant = built("--act-map", "--act-stick", "--act-axes", "sa", "--telescope-lost-motion", str(file), "--dead-time", "0")
    go = lambda v, n: sum(plant.step(np.array([0, 0, 0, v, 0]), None)[3] for _ in range(n)) * 0.01  # noqa: E731
    go(0.01, 100)
    assert go(0.01, 50) == pytest.approx(0.005)
    assert go(0.0, 100) == 0.0  # kept while it stands
    assert go(-0.01, 30) == pytest.approx(0.0, abs=1e-12)  # 2 x 3 mm taken up
    assert go(-0.0002, 100) == pytest.approx(-0.0004)  # no smallest speed
    assert go(0.01, 100) == pytest.approx(0.008)
    file.write_text(json.dumps(dict(positive=[1.0] * 11, negative=[1.0] * 11, pull_in_m=1e-6, push_out_m=1e-6, valve=dict(shut_s=0.12, open_s=0.10))))
    plant = built("--act-map", "--act-stick", "--act-axes", "sa", "--telescope-lost-motion", str(file), "--dead-time", "0")
    step = lambda v, n: [plant.step(np.array([0, 0, 0, v, 0]), None)[3] for _ in range(n)]  # noqa: E731
    assert np.flatnonzero(np.array(step(0.01, 40)) > 0)[0] == 22
    back = np.array(step(-0.01, 8) + step(0.01, 40))  # 80 ms to the other side pass no oil, but shut the valve
    assert (back >= 0).all() and (back[12:30] == 0).all() and (back[32:] > 0).all()


def test_axes_off_the_layers_keep_c3_dead_time():
    plant = built("--act-chain", "--chain-axes", "sw")  # boom..rotator: no --act-* layer
    out = [plant.step(np.array([0, 0.01, 0, 0, 0]), None)[1] for _ in range(8)]
    assert out == [0.0] * 6 + [0.01] * 2  # 0.06 s at 0.01 s


def test_ring_width_follows_the_boom_force():
    model = argparse.Namespace(dof_solref=np.zeros((3, 2)), dof_solimp=np.zeros((3, 5)),
                               dof_frictionloss=np.zeros(3), opt=argparse.Namespace(timestep=5e-4))
    plant = argparse.Namespace(model=model, _planned_dof=np.array([2, 0, 1]))
    ring = built("--slew-ring", "--act-params", '{"ring": {"sw": [100.0, 0.02]}}', plant=plant)
    ring.reset(tau=np.array([0.0, 5e4, 0, 0, 0]))
    assert model.dof_frictionloss[2] == pytest.approx(1100.0)
    assert tuple(model.dof_solref[2]) == (1e-3, 1.0)
    ring.step(np.array([0.0, 1e5, 0, 0, 0]), None)  # stub C3 returns its command as the force
    assert model.dof_frictionloss[2] == pytest.approx(2100.0)


def test_slew_hold_stands_while_the_valve_is_shut():
    model = argparse.Namespace(dof_solref=np.zeros((3, 2)), dof_solimp=np.zeros((3, 5)),
                               dof_frictionloss=np.zeros(3), opt=argparse.Namespace(timestep=5e-4))
    plant = argparse.Namespace(model=model, _planned_dof=np.array([2, 0, 1]),
                               h_eff=np.array([-300.0, 0, 0, 0, 0]))
    hold = built("--act-chain", "--chain-axes", "sw", "--slew-hold", "1604", plant=plant)
    hold.inner.tau = np.array([900.0, 0, 0, 0, 0])
    friction, force = [], []
    for u in [0.0] * 3 + [0.01] * 15 + [0.0] * 15:
        hold.step(np.array([u, 0, 0, 0, 0]), None)
        friction.append(model.dof_frictionloss[2])
        force.append(hold.inner.tau[0])
    dead = 10  # chain dead time 0.10 s at 0.01 s
    assert friction == [1604.0] * (3 + dead) + [0.0] * 15 + [1604.0] * (15 - dead)
    assert force[3 + dead - 1] == 900.0 and force[3 + dead] == -300.0


def test_valve_hold_stiffens_only_shut_axes_and_keeps_the_force():
    hold = built("--act-chain", "--chain-axes", "sw", "--act-map", "--act-delay", "--valve-hold", "8", "1", "3", "1", "1")
    seen = []
    hold.inner.step = lambda v, dq: seen.append(hold.inner._k.copy())
    for u in [0.0] * 3 + [0.01] * 15 + [0.0] * 15:
        hold.step(np.array([u, u, u, 0, 0]), None)
    seen = np.array(seen)
    assert list(seen[:, 0]) == [800.0] * 13 + [100.0] * 15 + [800.0] * 5  # chain dead time 0.10 s at 0.01 s
    assert list(seen[:, 2]) == [300.0] * 9 + [100.0] * 15 + [300.0] * 9  # arm 0.06 s
    assert (seen[:, 1] == 100.0).all() and (hold.inner._k == 100.0).all()


def test_slew_one_valve_driver_chambers_and_friction():
    model = argparse.Namespace(dof_solref=np.zeros((3, 2)), dof_solimp=np.zeros((3, 5)), dof_damping=np.zeros(3),
                               dof_frictionloss=np.zeros(3), opt=argparse.Namespace(timestep=5e-4))
    plant = argparse.Namespace(model=model, _planned_dof=np.array([2, 0, 1]))
    a = built("--slew-one", os.path.join(os.path.dirname(__file__), "slew_one_1118.json"), plant=plant)
    p, still = a.p, np.zeros(5)
    a.reset(tau=np.array([-2000.0, 5e4, 0, 0, 0]))
    assert a.inner.tau[0] == pytest.approx(-2000.0) and a.pa == p["tank"]  # holds what it is given
    assert model.dof_frictionloss[2] == pytest.approx(p["friction"][0] + 5e4 * p["friction"][1])
    push = np.array([1e-9, 5e4, 0, 0, 0])
    b0 = a.pb
    for u in [push] * 9 + [still] * 40:  # 90 ms: the valve does not open
        a.step(u, still)
    assert (a.pa, a.pb) == (p["tank"], b0)
    for _ in range(22):  # shut 0.12 s + side kept 0.10 s
        a.step(push, still)
    assert a.pb == b0
    for _ in range(100):  # far chamber drains to the tank, near one fills
        a.step(push, still)
    assert a.pb - p["tank"] < 0.1 * (b0 - p["tank"])
    assert a.pa - p["tank"] == pytest.approx(p["chamber_stiffness"] * p["flow_left"][1][1] * 0.905, rel=0.02)
    pa = a.pa
    for _ in range(20):  # shut: trapped, the column's turn compresses it
        a.step(still, still)
    pa, pb = a.pa, a.pb
    a.step(still, np.array([-1e-3, 0, 0, 0, 0]))
    assert a.pa - pa == pytest.approx(p["chamber_stiffness"] * 1e-5) and a.pb == max(p["tank"], pb - p["chamber_stiffness"] * 1e-5)


def test_slew_one_inlet_by_the_valve_current():
    model = argparse.Namespace(dof_solref=np.zeros((3, 2)), dof_solimp=np.zeros((3, 5)), dof_damping=np.zeros(3),
                               dof_frictionloss=np.zeros(3), opt=argparse.Namespace(timestep=5e-4))
    plant = argparse.Namespace(model=model, _planned_dof=np.array([2, 0, 1]))
    a = built("--slew-one", os.path.join(os.path.dirname(__file__), "slew_one_valve_1118.json"), plant=plant)
    a.sp = lambda u: u
    small, wide = [], []
    for sp, q in ((0.0138, small), (0.060, wide)):
        a.reset()
        for _ in range(60):
            a.step(np.array([sp, 0, 0, 0, 0]), np.zeros(5))
            q.append(a.q_in)
    small, wide = np.array(small), np.array(wide)
    first = np.argmax(wide > 0)
    assert first == np.argmax(np.array(wide) > 0) and wide[first + 5] > 0.8 * wide[-1]  # wide: with the current
    assert small[first + 7] == 0.0 and small[first + 25] == pytest.approx(small[-1], rel=0.1)  # step: after its ramp
