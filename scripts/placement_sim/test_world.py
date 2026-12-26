import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
world = pytest.importorskip("world")  # harness: crane_model, mujoco

FLOOR = '<body pos="0 0 -0.1"><geom type="box" size="5 5 .1"/></body>'  # static
BOX = (
    '<body name="b" pos="1 2 0.1"><freejoint/>'
    '<geom name="g" type="box" size=".2 .2 .1" mass="50"/></body>'
)


@pytest.mark.parametrize("block_first", [False, True])  # contact geom1 / geom2 is the block
def test_hold_is_what_the_block_pulls_on_the_crane(block_first):
    body = BOX + FLOOR if block_first else FLOOR + BOX
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{body}</worldbody></mujoco>")
    d, b, g = mujoco.MjData(m), m.body("b").id, m.geom("g").id
    push = np.array([30.0, -20.0, 0.0])  # N, inside friction (mu 1 x 490 N): the box stays
    d.xfrc_applied[b, :3] = push
    for _ in range(2000):
        mujoco.mj_step(m, d)
    assert d.ncon and all((d.contact[i].geom1 == g) == block_first for i in range(d.ncon))
    stub = SimpleNamespace(model=m, data=d, mj=mujoco, hand_geoms=[g], mount=b)
    F, M = world.World._hold(stub)
    np.testing.assert_allclose(F, -push, atol=0.5)  # weight + floor: all but the push
    np.testing.assert_allclose(M, -np.cross(d.xipos[b], push), atol=0.5)


def test_elastic_joints_off_adds_nothing_and_unloaded_hanging_on_is_the_rigid_crane():
    run_wall = pytest.importorskip("run_wall")
    springs = pytest.importorskip("springs")
    tcp = {}
    for on in (False, True):
        opts, (perc, elmod) = run_wall.arguments(
            ["wall_2_1_store", "--elastic", "elastic", *(["--elastic-joints"] if on else [])]
        )
        w = world.World(opts, ["block_0"], [False], perc, elmod, None)
        names = {w.model.joint(j).name for j in range(w.model.njnt)}
        assert (w.springs is not None) == on and bool(names & set(springs.JOINTS)) == on
        q = run_wall.transfer_start(opts, "c0_b0")
        q[world.PASSIVE] = world.passive.hang(w.plant, q)  # pendulum hanging
        w.plant.set_state(q)
        if on:
            w.springs.settle()
            np.testing.assert_allclose(w.springs.angles, 0.0, atol=1e-12)
        tcp[on] = w.data.xpos[w.tcp].copy()
    np.testing.assert_allclose(tcp[True], tcp[False], atol=1e-9)


def test_hold_k_scales_the_plants_c3_and_restores_the_fit_exactly():
    run_wall = pytest.importorskip("run_wall")
    opts, (perc, elmod) = run_wall.arguments(["wall_2_1_store", "--elastic", "elastic"])
    w = world.World(opts, ["block_0"], [False], perc, elmod, None)
    w._seed(run_wall.transfer_start(opts, "c0_b0"))
    c3 = w.chain.actuator
    while not isinstance(c3, world.C3Actuator):
        c3 = vars(c3).get("inner") or vars(c3).get("layer")
    k = c3._k.copy()
    scale = np.array([5.9, 1.64, 1.0, 1.0, 1.0])
    w.hold_k(scale)
    tau, dq = c3.tau.copy(), np.full(5, 1e-3)
    w.chain.actuator.step(np.zeros(5), dq)  # through every wrapper the plant drives
    np.testing.assert_allclose(c3.tau - tau, -k * scale * dq * c3.timestep, rtol=1e-9, atol=1e-12)
    w.hold_k(None)
    assert c3._k.tobytes() == k.tobytes()


def test_sprung_replay_plant_seats_the_springs_as_the_world_does():
    run_wall = pytest.importorskip("run_wall")
    replay = pytest.importorskip("replay")
    opts, (perc, elmod) = run_wall.arguments(
        ["wall_2_1_store", "--elastic", "elastic", "--elastic-joints"]
    )
    w = world.World(opts, ["block_0"], [False], perc, elmod, None)
    q = run_wall.transfer_start(opts, "c0_b0")
    w.attach("block_0", q)  # _seed
    plant, _, _ = replay.build(opts, world.MASS, sprung=True)  # springs before the payload
    seated = replay.seat(plant, q)
    assert np.abs(w.springs.angles).max() > 1e-3  # loaded: the springs give
    np.testing.assert_allclose(plant.springs.angles, w.springs.angles, atol=1e-9)
    np.testing.assert_allclose(seated[world.PASSIVE], w.plant.q[world.PASSIVE], atol=1e-9)


def test_boom_play_holds_the_encoder_and_passes_the_filter():
    p = world.BoomPlay(0.012)
    p.start(1.0)
    path = np.r_[np.linspace(1.0, 0.95, 500), np.full(300, 0.95), np.linspace(0.95, 0.957, 100), np.full(300, 0.957)]
    enc, dv = [], []
    for x in path:
        p.update(x)
        enc.append(p.encoder)
        dv.append(p.dv)
    assert enc[100] == pytest.approx(0.988)  # 10 of 12 mrad down: stands
    assert enc[799] == pytest.approx(0.95)  # at the low end
    assert enc[-1] == pytest.approx(0.95) and p.hidden == pytest.approx(0.007)  # partly back up: stands
    assert p.dq == pytest.approx(0.007, abs=1e-5) and abs(p.dv) < 1e-5  # at rest the filter gives the encoder
    assert min(dv) < -5e-3 and max(dv) > 5e-3  # in the play the gyro shows part of the speed


def test_boom_play_moves_the_block_not_the_reported_pose():
    run_wall = pytest.importorskip("run_wall")
    with pytest.raises(SystemExit):
        run_wall.arguments(["wall_2_1_store", "--boom-play", "0.012"])
    opts, (perc, elmod) = run_wall.arguments(
        ["wall_2_1_store", "--elastic", "elastic", "--elastic-joints", "--boom-play", "0.012"]
    )
    w = world.World(opts, ["block_0"], [False], perc, elmod, None)
    q = run_wall.transfer_start(opts, "c0_b0")
    w.attach("block_0", q)
    np.testing.assert_allclose(w.q[world.PLANNED], q[world.PLANNED], atol=1e-12)  # the recorded encoder
    np.testing.assert_allclose(w.track.q[0], q[world.PLANNED], atol=1e-12)
    w.plant.forward()  # the elastic offset set at the start
    tcp, block, tip = w.fk_tcp()[0], w.block_pose("block_0")[:3], w.q[4]
    x = w.plant.q
    x[1] -= 0.010  # boom sinks inside the play, load plumb
    x[4] += 0.010
    w.plant.set_state(x)
    for _ in range(300):
        w.play.update(w.plant.q[1])
    w._elastic()
    w.plant.forward()
    down = w.block_pose("block_0")[:3] - block
    lever = np.hypot(*block[:2])
    assert w.q[1] == pytest.approx(q[1], abs=1e-5)
    assert down[2] == pytest.approx(-0.010 * lever, rel=0.1)
    assert w.q[4] - tip == pytest.approx(0.010, abs=5e-4)  # id16 less id15: the hidden turn read as swing
    seen = w.fk_tcp()[0] - tcp
    assert abs(seen[2]) < 0.002 and np.hypot(*seen[:2]) > 0.005  # height unseen, sideways a false swing


HERE = Path(__file__).parent
STATICS = ["--elastic", "elastic", "--elastic-joints", "--statics", str(HERE / "statics_1118.json")]


def test_statics_at_three_crane_poses_give_the_refits_tip_and_block():
    """statics_golden.json: records/.../measured_base/statics/cds/sim_check.py, set "final"."""
    run_wall = pytest.importorskip("run_wall")
    opts, (perc, elmod) = run_wall.arguments(
        ["wall_2_1_store", *STATICS, "--truck-roll", "-0.0201", "--truck-pitch", "0.0002", "--grasp-yaw-mean", "-0.02"]
    )
    s = opts.statics
    for g in json.loads((HERE / "statics_golden.json").read_text()):
        s["pickup_reach_m"]["wall_2_1_store"]["c0_b0"], s["HANG_sd_m"] = g["pickup_reach"], 0.0
        s["boom_play_start_rad"] = g["hidden"]  # the crane's at this reading, not after the lift
        w = world.World(opts, ["b"], [False], perc, elmod, None)
        for again in (False, True):  # at the same pose: the elastic offset is written again
            if again:
                w.release()
                w.place_block("b", (50.0, 50.0, 0.3, 0.0))
            w.attach("b", g["q"], opts.grasp_yaw_mean, g["offset"], 0.0, g["offset"], run_wall.hangs(opts, ["c0_b0"])[0])
        w.plant.forward()  # the elastic offset set at the start
        assert w.q[4] == pytest.approx(g["tip_reported"], abs=1e-5)
        assert w.springs.angles[0] == pytest.approx(g["base_spring"], abs=1e-6)
        block = w.block_pose("b")
        np.testing.assert_allclose(block[:3], g["block"], atol=1e-4)
        np.testing.assert_allclose(w.to_truck(block)[:3], g["block_truck"], atol=1e-4)
        np.testing.assert_allclose(w.to_truck(w.to_truck(block), back=True), block, atol=1e-12)
    k = w.model.body("moved_with_q1").id  # a mark on the column, as the lidar: moves over the ground, not for the truck
    mark = lambda: w.data.xpos[k] + w.data.xmat[k].reshape(3, 3) @ [1.0, 0.5, 2.5]  # noqa: E731
    tilted, seen = mark(), w.to_truck(mark())
    w.data.qpos[w.springs.qpos[0]] = 0.0
    mujoco.mj_kinematics(w.model, w.data)
    assert np.linalg.norm(tilted - mark()) > 5e-3
    np.testing.assert_allclose(seen, mark(), atol=1e-9)


def test_boom_play_share_moves_the_encoder_inside_the_play():
    p = world.BoomPlay(0.0125, 0.35, 0.0112)
    p.start(1.0)
    assert p.hidden == pytest.approx(0.0112) and p.encoder == pytest.approx(0.9888)

    def to(x):
        a = p.boom, p.encoder
        for v in np.linspace(a[0], x, 50):
            p.update(v)
        return p.encoder - a[1]

    assert to(0.990) == pytest.approx(-0.0035) and p.hidden == pytest.approx(0.0047)  # sinks inside: 35 %
    to(0.950)
    assert p.hidden == 0.0 and p.encoder == 0.950  # low end: together
    assert to(0.955) == pytest.approx(0.35 * 0.005) and p.hidden == pytest.approx(0.65 * 0.005)  # turned round
    assert to(1.000) == pytest.approx(0.045 - (0.0125 - 0.65 * 0.005)) and p.hidden == pytest.approx(0.0125)  # high end
    assert to(0.995) == pytest.approx(-0.35 * 0.005)


def test_statics_refuse_what_would_count_twice():
    run_wall = pytest.importorskip("run_wall")
    plan = ["wall_2_1_store", *STATICS]
    opts, (_, el) = run_wall.arguments([*plan, "--in-hand-offset", str(HERE / "in_hand_1118.json"), "--in-hand-bias", "1"])
    assert (el.S2, el.A2, el.TIP_ZERO) == (0.0040, -0.0128, 0.0093) and not np.any(opts.in_hand_bias)
    d = run_wall.hangs(opts, ["c0_b0", "c0_b1", "c1_b0"])
    np.testing.assert_array_equal(d, run_wall.hangs(opts, ["c0_b0", "c0_b1", "c1_b0"]))
    opts.statics["HANG_sd_m"] = 0.0
    np.testing.assert_allclose(run_wall.hangs(opts, ["c0_b0", "c0_b1", "c1_b0"]), [0.9756, 0.9876, 0.9434], atol=1e-4)  # nearer: deeper
    assert 0.0 < np.abs(d - [0.9756, 0.9876, 0.9434]).max() < 0.04
    for extra in (["--boom-play", "0.012"], ["--elastic-scale", "gain=1"], ["--pickup-shift", "motion"],
                  ["--measure", "relative"], ["--mount", "tip"], ["--day", "1116"]):
        with pytest.raises(SystemExit):
            run_wall.arguments([*plan, *extra])
    with pytest.raises(SystemExit):
        run_wall.arguments([a for a in plan if a != "--elastic-joints"])
    run_wall.arguments(plan[:4])
    assert (el.S2, el.IN_AIR_HANG) == (0.0229, 0.989 + 0.0256)  # off: model F again
