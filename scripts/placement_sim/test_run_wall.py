import argparse
import json
from pathlib import Path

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


def test_in_hand_offset_moves_block_and_mass_and_replaces_the_bias(tmp_path):
    f = tmp_path / "offset.json"
    f.write_text('{"mean": [0.05, 0], "wall_sd": [0.02, 0], "grasp_sd": [0.01, 0], "bias_sd": [0.001, 0.005]}')
    o, (per, el) = run_wall.arguments(["wall_2_1_d45", "--in-hand-bias", "1", "--in-hand-offset", str(f)])
    np.testing.assert_allclose(o.in_hand_bias, (0.2, 0.2))
    d = run_wall.in_hand_offsets(o, 3)
    np.testing.assert_array_equal(d, run_wall.in_hand_offsets(o, 3))
    o.seed = 1
    assert not np.any(d[:, 0] == run_wall.in_hand_offsets(o, 3)[:, 0])
    w = run_wall.W.World(o, ["a", "b"], [False] * 2, per, el, np.random.default_rng(0))
    q = np.array([0.1, 0.9, 0.0, 0.7, 0.67, np.pi / 2, 0.0, 0.3])
    seen = []
    for block, c in zip("ab", (np.zeros(2), d[0])):
        w.attach(block, q, shift=c, com=c)
        m, dat = w.model, w.data
        R = dat.xmat[w.mount].reshape(3, 3)
        seen.append(np.r_[R.T @ (dat.xpos[w.hand] - dat.xpos[w.mount]), m.body_ipos[w.mount], w.plant.q[5]])
        w.release()
    move = seen[1] - seen[0]
    np.testing.assert_allclose(move[:2], d[0], atol=2e-3)  # elastic offset turns with the hang
    assert move[3] == pytest.approx(move[0] * run_wall.W.MASS / (run_wall.W.MASS + w.mount_inertial[0]), abs=2e-3)
    assert abs(move[6]) == pytest.approx(0.475 * d[0, 0], abs=0.004)


def test_measured_depth_replaces_the_draw():
    slots = ["c0_b0", "c1_b0"]
    statics = json.loads((Path(run_wall.__file__).parent / "statics_1118.json").read_text())
    o = argparse.Namespace(statics=statics, seed=1, plan="wall_2_1_store", grasp_depth=None, tree_heights=None)
    drawn = run_wall.hangs(o, slots)
    o.grasp_depth = {"c0_b0": -0.0185}
    depth = run_wall.hangs(o, slots)
    assert depth[0] == pytest.approx(0.947 - 0.052 * (4.36 - 4.93) - 0.0185 - 0.001)
    assert depth[1] == drawn[1]
