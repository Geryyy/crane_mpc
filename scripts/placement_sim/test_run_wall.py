import numpy as np
import pytest

run_wall = pytest.importorskip("run_wall")  # harness: acados, mujoco


def test_1116_course_start_flies_the_tilt_leg():
    T_w = np.array([-11.0, 1.0, 0.3])  # rot90 c0_b0, approach = target
    on_1118 = run_wall.approach_k0(T_w[:2], T_w, "1118")
    np.testing.assert_allclose(on_1118, run_wall.W.to_k0(T_w[:2]))
    leg = run_wall.approach_k0(T_w[:2], T_w, "1116") - on_1118
    np.testing.assert_allclose(leg, (0.065, -0.062), atol=0.005)  # field course starts, 5 / 5
