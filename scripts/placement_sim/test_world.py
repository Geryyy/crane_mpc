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
