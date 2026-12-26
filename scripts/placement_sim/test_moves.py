import numpy as np
import pytest

run_wall = pytest.importorskip("run_wall")  # harness: acados, mujoco
moves = pytest.importorskip("moves")

# 18 Nov 15-42-39-run2 c0_b0 stroke request: measured joints, logged K8 target and tool yaw
Q0 = np.array([0.1135075, 0.81220532, 0.0451013, 0.7519922, 0.73740037, 1.56032397, -0.67781719, 0.18744736])
XYZ, YAW = np.array([5.46, 0.62, 0.07]), np.radians(45.0)


def test_grip_ik_deployed_takes_the_grip_servers_telescope():
    held = moves.Moves(run_wall.arguments(["wall_2_1_d45"])[0])
    assert held.deployed_ik is None and held.ik(XYZ, YAW, Q0)[3] == Q0[3]
    mv = moves.Moves(run_wall.arguments(["wall_2_1_d45", "--grip-ik", "deployed"])[0])
    q = mv.ik(XYZ, YAW, Q0)
    assert q[3] == mv.deployed_ik(XYZ, YAW, Q0)[3]
    assert q[3] - Q0[3] == pytest.approx(0.0372, abs=0.001)  # the crane's reference: +37.2 mm
    np.testing.assert_allclose(mv.fk(q), XYZ, atol=1e-4)
    assert mv.ik(XYZ, YAW, Q0, {"q4_big_telescope": 0.76})[3] == 0.76  # pinned: as before
