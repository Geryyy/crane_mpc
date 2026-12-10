import numpy as np
import perception as P
import pytest

Q = np.array(P.TIP_REFERENCE_Q)
SIZE = (0.9, 0.6, 0.6)
WORLD = {
    "target": {"pose": (6.14, 1.03, -0.65, np.pi / 2), "size": SIZE},
    "grasped": {"pose": (6.14, 0.11, 0.0, np.pi / 2 + 0.03), "size": SIZE},
}
OFF = {name: 0.0 for name in P.SOURCES}
FRAME = dict(OFF, mount=1.0, encoder_scale=1.0, direction=1.0, fk_chain=1.0)


def state(q=Q, direction=1.0, payload=880.0):
    return {"q": np.array(q), "slew_direction": direction, "payload_kg": payload}


@pytest.mark.parametrize("mount", P.MOUNTS)
def test_all_sources_off_is_the_truth(mount):
    lidar = P.Perception(OFF, seed=0)
    for block in WORLD:
        estimate = lidar.measure_block(WORLD, block, state(), mount)
        np.testing.assert_allclose(estimate, WORLD[block]["pose"], atol=1e-9)
    relative = lidar.measure_relative(WORLD, "grasped", "target", state(), mount)
    truth = np.subtract(WORLD["grasped"]["pose"], WORLD["target"]["pose"])
    np.testing.assert_allclose(relative, truth, atol=1e-9)


@pytest.mark.parametrize("mount", P.MOUNTS)
def test_frame_errors_cancel_in_one_scan(mount):
    lidar = P.Perception(FRAME, seed=1)
    truth = np.subtract(WORLD["grasped"]["pose"], WORLD["target"]["pose"])
    relative = lidar.measure_relative(WORLD, "grasped", "target", state(), mount)
    absolute = lidar.measure_block(WORLD, "target", state(), mount)
    absolute_error = np.linalg.norm((absolute - WORLD["target"]["pose"])[:3])
    assert absolute_error > 0.02
    # what is left: the frame tilt turns the pair vector (0.65 m of height on the tip)
    assert np.linalg.norm((relative - truth)[:3]) < 0.25 * absolute_error


def test_column_static_block_shift_per_slew_is_the_11_18_slope():
    lidar = P.Perception(
        dict(OFF, mount=1.0, encoder_scale=1.0, angle_scale=1.0), seed=0
    )
    block = {
        "b": {
            "pose": (4.2 * np.cos(Q[0]), 4.2 * np.sin(Q[0]), -0.65, 0.0),
            "size": SIZE,
        }
    }
    turned = Q.copy()
    turned[0] += np.radians(10)
    shift = (
        lidar.measure_block(block, "b", state(turned, 0), "column")[:2]
        - lidar.measure_block(block, "b", state(Q, 0), "column")[:2]
    )
    assert 2.5e-3 < np.linalg.norm(shift) < 6.5e-3  # 4.2 [3.0, 7.1] mm per 10 deg


def test_touching_tops_read_the_pitch_short():
    lidar = P.Perception(dict(OFF, merge=1.0), seed=0)
    gap = 0.03
    world = {
        "a": {"pose": (4.5, 0.0, -0.65, np.pi / 2), "size": SIZE},
        "b": {"pose": (4.5, 0.9 + gap, -0.65, np.pi / 2), "size": SIZE},
    }
    scan = lidar.scan(world, ["a", "b"], state(Q, 0), "column")
    pitch = scan["b"][1] - scan["a"][1]
    assert 0.9 + gap - pitch == pytest.approx((1 - P.ROW_RECOVERY) * gap, abs=0.004)


def test_unknown_source_is_refused():
    with pytest.raises(ValueError):
        P.Perception({"noize": 1.0})
