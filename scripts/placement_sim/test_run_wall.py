import numpy as np
import pytest

run_wall = pytest.importorskip("run_wall")  # harness: acados, mujoco


def test_1116_course_start_flies_the_tilt_leg():
    T_w = np.array([-11.0, 1.0, 0.3])  # rot90 c0_b0, approach = target
    on_1118 = run_wall.approach_k0(T_w[:2], T_w, "1118")
    np.testing.assert_allclose(on_1118, run_wall.W.to_k0(T_w[:2]))
    leg = run_wall.approach_k0(T_w[:2], T_w, "1116") - on_1118
    np.testing.assert_allclose(leg, (0.065, -0.062), atol=0.005)  # field course starts, 5 / 5


@pytest.mark.parametrize("times", [["0", "1", "2", "3", "nan"], ["0", "1", "1", "2", "3"], ["0", "1"]])
def test_release_seq_takes_five_increasing_finite_times(times):
    run_wall.arguments(["wall_2_1_d45", "--release-seq", "0", "1", "2", "3", "4"])
    with pytest.raises(SystemExit):
        run_wall.arguments(["wall_2_1_d45", "--release-seq", *times])
