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
