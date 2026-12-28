import argparse
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
world = pytest.importorskip("world")
run_wall = pytest.importorskip("run_wall")
from test_actuation import built  # noqa: E402
from test_world import STATICS  # noqa: E402

HERE = Path(__file__).resolve().parent
SLEW = ["--slew-one", str(HERE / "slew_one_valve_1118.json")]
EXACT = [f"{k}=0" for k in ("zero", "hysteresis", "gain_error", "lag_s", "seat", "seat_yaw", "joints", "station", "prism", "noise", "angle", "latency_s")]
EXACT[3] = "lag_s=1e-6"


def crane(*change, values=()):
    opts, (perc, el) = run_wall.arguments(["wall_2_1_store", *STATICS, *SLEW, "--crane-settings", "--idle-off", "--release-seq", "--change", *change, "--change-set", *EXACT, *values])
    w = world.World(opts, ["block_0"], [False], perc, el, None)
    shift, turn = w.pads.grasp() if w.pads else (np.array([0.02, 0.01]), 0.0)
    w.attach("block_0", run_wall.transfer_start(opts, "c0_b0"), turn, shift, 0.0, shift)
    if w.place_of:
        w.place_of.attached()
    w.controller(False)
    return w


def turn(w, s):
    for _ in range(int(round(s / 0.01))):
        w.tick()


def test_fine_valve_fills_a_chamber_at_any_small_command_and_holds_at_zero():
    small, zero = np.array([3e-4, 0, 0, 0, 0]), np.zeros(5)
    model = lambda: argparse.Namespace(dof_solref=np.zeros((1, 2)), dof_solimp=np.zeros((1, 5)), dof_damping=np.zeros(1),  # noqa: E731
                                       dof_frictionloss=np.zeros(1), opt=argparse.Namespace(timestep=5e-4))
    both = [built(*SLEW, plant=argparse.Namespace(model=model(), _planned_dof=np.array([0]))) for _ in range(2)]
    from changes import FineValve

    a, today = both
    a.fine = FineValve(argparse.Namespace(seed=0, change_set=EXACT), a.dt, 1.0 / 386.0)
    rise = {}
    for x in both:
        x.reset()
        start = x.pa
        for _ in range(int(0.05 / x.dt)):
            x.step(small, zero)
        rise[x is a] = x.pa - start
    assert rise[True] == pytest.approx(a.p["chamber_stiffness"] * 3e-4 * 0.05, rel=0.02) and rise[False] == 0.0
    pa = a.pa
    for _ in range(50):
        a.step(zero, zero)
    assert a.pa == pa  # seat valve
    fast = np.array([0.1, 0, 0, 0, 0])  # main valve: same inflow once it is open
    for x in both:
        for _ in range(int(1.0 / x.dt)):
            x.step(fast, zero)
    assert a.q_in == pytest.approx(today.q_in) and a.q_in > 0.05


def test_driven_links_put_the_block_where_they_are_told_and_let_go():
    w = crane("hang-drive", values=["seals=0"])
    turn(w, 5.0)
    start, pivot = w.block_pose("block_0"), w.data.xanchor[w.model.dof_jntid[w.drive.dof[0]]].copy()
    w.drive.on(start[:2] + [0.03, -0.02], lambda: w.block_pose("block_0"))
    turn(w, 6.0)
    now = w.block_pose("block_0")
    np.testing.assert_allclose(now[:2] - start[:2], [0.03, -0.02], atol=2e-3)
    np.testing.assert_allclose(w.data.xanchor[w.model.dof_jntid[w.drive.dof[0]]][:2], pivot[:2], atol=2e-3)  # the crane stays
    np.testing.assert_allclose(w.drive.shift, [0.03, -0.02], atol=4e-3)  # stiffness as worked out
    w.drive.off()
    turn(w, 40.0)
    np.testing.assert_allclose(w.block_pose("block_0")[:2], start[:2], atol=4e-3)
    assert not np.any(w.data.xfrc_applied)


def test_tracked_block_is_the_true_one_and_the_joints_miss_what_they_do_not_see():
    w = crane("seat", "tracker")
    turn(w, 3.0)
    np.testing.assert_allclose(w.place_of.block(), w.block_pose("block_0"), atol=1e-3)
    assert np.allclose(w.hand_pos[:2], 0.0)  # pads: centred
    w = crane("seat")
    turn(w, 3.0)
    miss = w.place_of.block() - w.block_pose("block_0")
    tool = w.fk_tcp()[0] - w.data.xpos[w.tcp] - w.offset  # as reported less true
    lean = 0.95 * (w.fk_tcp()[1][:2, 2] - w.data.xmat[w.tcp].reshape(3, 3)[:2, 2])
    np.testing.assert_allclose(miss[:2], (tool[:2] + lean), atol=4e-3)
    assert 5e-3 < np.hypot(*miss[:2]) < 0.1


def test_near_lidar_gives_the_block_against_the_first_one_and_drops_a_single_jump(tmp_path, monkeypatch):
    import json

    import detector

    answers = []

    class Core:
        def __init__(self, *a): pass
        def __call__(self, points, origin, request): return answers.pop(0)(request)

    monkeypatch.setattr(detector, "Detector", Core)
    f = tmp_path / "near.json"
    f.write_text(json.dumps(dict(body="jaw", sensors=[np.eye(4).tolist()], settings={})))
    opts, (perc, el) = run_wall.arguments(["wall_2_1_store", *STATICS, *SLEW, "--perception", "perception", "--jaw-occlusion", "--crane-settings", "--idle-off", "--release-seq",
                                           "--change", "near-lidar", "--near-lidar", str(f), "--change-set", "mount=0", "turn=0", "sway=0", "prior=0"])
    w = world.World(opts, ["block_0", "block_1"], [False, False], perc, el, None)
    first = np.array([5.0, -2.0, -0.84, 0.3])
    w.place_block("block_0", first)
    w.attach("block_1", run_wall.transfer_start(opts, "c0_b1"), 0.0, (0.0, 0.0), 0.0)
    held, w.near.lidar._returns = w.block_pose("block_1"), lambda *a: np.array([[0.0, 0.0, 0.0]])
    monkeypatch.setattr(detector, "surface_distance", lambda p: np.zeros(len(p)))
    off = lambda d: lambda r: (held + d if r["mode"] == "GRASPED" else first)  # noqa: E731
    told = first + [0.01, -0.02, 0.0, 0.0]  # as refined: misread
    good, bad, truth = off(0.0), off([0.08, 0, 0, 0]), off(0.0)
    answers[:] = [good, truth, good, truth]
    np.testing.assert_allclose(w.near.read(("block_0", told))[:3], (held + told - first)[:3], atol=1e-9)
    answers[:] = [bad, truth, good, truth, good, truth]
    np.testing.assert_allclose(w.near.read(("block_0", told))[:3], (held + told - first)[:3], atol=1e-9)
    assert w.near.count == dict(read=2, jump=3, lost=0)
    answers[:] = [lambda r: None, truth] * 3
    assert w.near.read(("block_0", told)) is None and w.near.count["lost"] == 3


def test_mount_scale_goes_from_the_told_head_to_the_true_one():
    perception = pytest.importorskip("perception")
    cs, at = dict(q=np.zeros(8), slew_direction=0), {}
    for s in (0.3, 1.0):
        p = perception.Perception(dict(mount=s, encoder_scale=0, direction=0), 0, set_s=True)
        p.mount_error["column"] = (np.zeros(3), np.zeros(3))
        true, told = p._sensor_poses(cs, "column")
        at[s] = np.linalg.inv(told) @ true
    turn = lambda T: np.arccos((np.trace(T[:3, :3]) - 1) / 2)  # noqa: E731
    np.testing.assert_allclose(at[0.3][:3, 3], 0.3 * at[1.0][:3, 3], atol=1e-6)
    assert turn(at[0.3]) == pytest.approx(0.3 * turn(at[1.0])) and np.linalg.norm(at[1.0][:3, 3]) > 0.01


def test_once_more_takes_the_miss_out_and_only_beside_a_face():
    from types import SimpleNamespace

    import sequence

    for A, free in (((1.0, 0.0), [1, 1]), ((1.1, 0.0), [0, 1])):
        w = SimpleNamespace(t=0.0)
        seq = sequence.Sequence(w, None, SimpleNamespace(slow_down=1, plan="p", change=["reread"]))
        seq.T, seq.A, seq.block, seq.ev = np.array([1.0, 0.0, 0.3]), np.array(A), "b", {"steps": [{}]}
        block, went = np.array([1.02, -0.03]), []

        def descend(xy, z, fine=False, block=block, went=went):
            block += np.asarray(xy) - (went[-1] if went else [1.0, 0.0])
            went.append(np.asarray(xy))

        seq.descend, seq.measure = descend, lambda b, s, block=block: np.r_[block, 0.65, 0.0]
        assert seq.once_more(0.65, np.zeros(2)) is None and len(went) == 1
        np.testing.assert_allclose(went[0] - [1.0, 0.0], np.array([-0.02, 0.03]) * free, atol=1e-12)


def test_long_read_takes_the_place_along_the_block_from_one_reading():
    w = crane("tracker", "long-read")
    turn(w, 3.0)
    p, true = w.place_of, w.block_pose("block_0")
    assert p.along is None
    axis = np.array([np.cos(true[3]), np.sin(true[3])])
    p.read(np.r_[true[:2] + 0.03 * axis + 0.05 * np.array([-axis[1], axis[0]]), 0.0, 0.0])
    np.testing.assert_allclose((p.block() - true)[:2], 0.03 * axis, atol=1e-3)


def test_pads_centre_the_block_and_leave_the_reading_alone():
    w = crane("pads")
    assert np.allclose(w.hand_pos[:2], 0.0) and w.place_of is None


def test_one_scan_drops_what_both_readings_have_in_common():
    from types import SimpleNamespace

    import sequence

    first, held, wrong = np.array([5.0, 1.0, -0.8, 0.2]), np.array([5.1, 2.0, 0.1, 0.25]), np.array([0.03, -0.02, 0.0, 0.01])
    w = SimpleNamespace(tool_frames=lambda: (None, None), perception=SimpleNamespace(measure_block=lambda w, b, cs, mount: first + wrong))
    seq = sequence.Sequence(w, None, SimpleNamespace(slow_down=1, plan="p", mount="column", change=["one-scan"]))
    told = first + [0.01, 0.0, 0.0, 0.0]
    seq.ref = "block_0", told
    np.testing.assert_allclose(seq.against_first(held + wrong, {}), np.r_[(held + told - first)[:2], held[2], 0.25], atol=1e-12)
