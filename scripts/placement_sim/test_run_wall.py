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


@pytest.mark.parametrize(
    "flags",
    [
        ["--release-ramp", "-0.21", "0.47"],  # without --release-seq
        ["--release-seq", "--release-ramp", "0.5", "0.4"],
        ["--release-seq", "--release-ramp", "-0.6", "0.4"],  # before act: act - free = -0.56
        ["--release-seq", "--release-ramp", "0", "3.6"],  # past end: end - free = 3.56
        ["--release-seq", "--release-ramp", "0", "nan"],
    ],
)
def test_release_ramp_needs_release_seq_and_fits_between_act_and_end(flags):
    run_wall.arguments(["wall_2_1_d45", "--release-seq", "--release-ramp", "-0.21", "0.47"])
    with pytest.raises(SystemExit):
        run_wall.arguments(["wall_2_1_d45", *flags])


@pytest.mark.parametrize(
    "flags",
    [
        ["--hold-k-scale", "5.9", "1", "1", "1", "1"],  # without --release-seq
        ["--release-seq", "--hold-k-scale", "5.9", "0", "1", "1", "1"],
        ["--release-seq", "--hold-k-scale", "5.9", "nan", "1", "1", "1"],
    ],
)
def test_hold_k_scale_needs_release_seq_and_positive_scales(flags):
    ok = ["--release-seq", "--hold-k-scale", "5.9", "1", "1", "1", "1"]
    run_wall.arguments(["wall_2_1_d45", *ok])
    with pytest.raises(SystemExit):
        run_wall.arguments(["wall_2_1_d45", *flags])


def test_grasp_com_tilts_the_hang_and_turns_with_the_rotator(tmp_path):
    f = tmp_path / "com.json"
    f.write_text('{"wall_2_1_d45": {"c0_b0": [0.05, 0.0]}}')
    o, (per, el) = run_wall.arguments(["wall_2_1_d45", "--grasp-com", str(f)])
    w = run_wall.W.World(o, ["a", "b", "c", "d"], [False] * 4, per, el, np.random.default_rng(0))
    q = np.array([0.1, 0.9, 0.0, 0.7, 0.67, np.pi / 2, 0.0, 0.3])
    tilt = {}
    for block, turn, com in zip("abcd", (0, 0, np.pi, np.pi), ((0, 0), o.grasp_com["c0_b0"]) * 2):
        q[6] = turn
        w.attach(block, q, com=com)
        tilt[turn, com[0]] = w.plant.q[5]
        w.release()
    d0, d180 = (tilt[k, 0.05] - tilt[k, 0] for k in (0, np.pi))
    assert abs(d0) == pytest.approx(0.0236, abs=0.003)  # 0.05 m x 880 kg / (m g d) of the tool with block
    assert d180 == pytest.approx(-d0, abs=1e-3)
