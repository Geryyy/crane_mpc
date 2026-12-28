from types import SimpleNamespace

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


def box_mesh(lo, hi):
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return corners, np.array(faces)


def test_occluder_rides_on_the_block_yaw():
    pose = np.array([4.5, 1.0, -0.65, 1.2])
    plate = P.Occluder([box_mesh((0.0, -0.35, 0.31), (0.5, 0.35, 0.33))])  # over block +x half
    origin = pose[:3] + (0.0, 0.0, 3.0)
    c, s = np.cos(pose[3]), np.sin(pose[3])
    tops = [pose[:3] + (c * x, s * x, 0.3) for x in (0.25, -0.25)]
    dirs = np.array([(t - origin) / np.linalg.norm(t - origin) for t in tops])
    under, beside = plate.ranges(origin, dirs, pose)
    assert under < 2.7 and beside == np.inf


def test_occluder_hides_its_block_from_the_scan():
    lidar = P.Perception(OFF, seed=0)  # no cloud source: still ray-cast
    pose = (4.5, 0.0, -0.65, np.pi / 2)
    shell = P.Occluder([box_mesh((-0.5, -0.35, -0.35), (0.5, 0.35, 0.35))])
    seen = {"b": {"pose": pose, "size": SIZE}}
    hidden = {"b": {"pose": pose, "size": SIZE, "occluder": shell}}
    assert lidar.measure_block(seen, "b", state(Q, 0), "column") is not None
    assert lidar.measure_block(hidden, "b", state(Q, 0), "column") is None


def test_tip_reads_a_block_under_the_gripper_frame_no_worse_than_fk():
    pytest.importorskip("mujoco")
    # the PZS100 frame from the tip: a patch of the top between two block edges, nothing past
    # any edge (11-18 rot90 c0_b1); a plate with a window just above the top stands in for it
    lo, hi, z = (-0.45, 0.0), (0.15, 0.3), (0.32, 0.34)
    window = P.Occluder([
        box_mesh((-1, -1, z[0]), (lo[0], 1, z[1])), box_mesh((hi[0], -1, z[0]), (1, 1, z[1])),
        box_mesh((lo[0], -1, z[0]), (hi[0], lo[1], z[1])),
        box_mesh((lo[0], hi[1], z[0]), (hi[0], 1, z[1]))])
    k5 = P._fk(Q, "TIP")[:3, 3]
    for yaw in (0.3, 2.4):
        pose = np.r_[k5[:2], k5[2] - 2.0, yaw]  # in the jaws, 2 m under K5
        fk = pose + (0.05, -0.03, 0.0, 0.02)
        world = {"b": {"pose": pose, "size": SIZE, "occluder": window}}
        reading = P.Perception(dict(OFF, noise=1.0), seed=0).measure_block(
            world, "b", dict(state(), priors={"b": fk}), "tip")
        assert np.linalg.norm(reading[:2] - pose[:2]) < 0.065  # FK 58 mm off; patch centre 210


class Still:
    """A crane holding still: the world Sequence.measure reads through."""

    t, carried = 0.0, None

    def __init__(self, lidar):
        self.blocks, self.perception = WORLD, lidar

    def tick(self):
        self.t += 0.01

    def crane_state(self):
        return state()


def test_relative_mode_reads_the_block_against_its_reference_in_one_scan():
    sequence = pytest.importorskip("sequence")  # world: mujoco
    error = {}
    for measure in ("absolute", "relative"):
        options = SimpleNamespace(slow_down=1.0, measure=measure, mount="tip")
        seq = sequence.Sequence(Still(P.Perception(FRAME, seed=1)), None, options)
        seq.ref, seq.ev = ("target", np.array(WORLD["target"]["pose"])), {"n_rel": 0, "n_abs": 0}
        reading = seq.measure("grasped", 0.1)
        error[measure] = np.linalg.norm(reading[:2] - WORLD["grasped"]["pose"][:2])
    assert seq.ev == {"n_rel": 1, "n_abs": 0}
    assert error["absolute"] > 0.02 and error["relative"] < 0.25 * error["absolute"]


def test_random_sources_draw_independently():
    actuation = pytest.importorskip("actuation")
    sources = ("perception", "shift", "yaw", "tilt", "bias", "creep")  # run_wall + actuation
    draws = np.array([actuation.stream(3, k).standard_normal(500) for k in sources])
    assert np.abs(np.corrcoef(draws)[np.triu_indices(len(sources), 1)]).max() < 0.2


def donor_table(path, bearing=-20.0, near=((0.1, -0.36, 0.05),)):
    rows = [f"d,run,{bearing},1,{x},{y},{z}" for x, y, z in near]
    path.write_text("\n".join(["donor,recording,bearing_deg,near,dx,y,dz", *rows]) + "\n")
    return path


def test_clutter_sits_on_the_side_the_lidar_sees_and_mirrors(tmp_path):
    D = pytest.importorskip("detector")
    clutter = D.Clutter(donor_table(tmp_path / "c.csv"))
    pose, rails = np.array([4.5, 0.0, 0.0, 0.0]), [(0.0, 0.27, -0.1), (0.02, -0.27, -0.1)]
    for lidar, xy in (((3.5, -4.0, 2.0), (0.12, -0.36)), ((5.5, -4.0, 2.0), (-0.08, -0.36)),
                      ((5.5, 4.0, 2.0), (-0.1, 0.36))):  # as recorded, other end, other side
        at = clutter.place(pose, np.array(lidar), rails, "d")[0] - pose[:3]
        assert at == pytest.approx((*xy, -0.05), abs=1e-9)


class Echo:
    """Stands in for the detector: keeps the returns."""

    def __init__(self, clutter):
        self.clutter = clutter

    def __call__(self, points, origin, request):
        self.points = points


def test_the_detector_gets_clutter_only_round_a_block_in_the_jaws(tmp_path):
    D = pytest.importorskip("detector")
    pose = np.array([4.5, 0.0, 0.2, 0.0])
    far = P.Occluder([box_mesh((-0.4, -0.3, 1.0), (0.4, 0.3, 1.1))])  # mesh out of the table's reach
    far.rails = np.array([(0.0, 0.27, -0.1), (0.0, -0.27, -0.1)])
    world = {"b": {"pose": pose, "size": SIZE, "occluder": far}}
    for mode, extra in (("GRASPED", 1), ("BLOCK", 0)):
        lidar = P.Perception(OFF, seed=0)
        lidar.detector = Echo(D.Clutter(donor_table(tmp_path / "c.csv", near=((0.1, -0.40, 0.05),
                                                                              (0.1, -0.40, 0.05)))))
        lidar.scan(world, ["b"], dict(state(Q, 0), request={"mode": mode}), "column")
        d = D.surface_distance(lidar.detector.points - pose[:3])
        assert ((d > 0.05) & (d < 0.25)).sum() == extra  # two returns, one ray: one is left
        assert ((np.abs(d) < 0.02).sum() > 200) and (d > 0.6).any()  # block, jaws' mesh or ground


def test_set_s_reads_a_block_as_the_calibration_says():
    # head truly at set S, scale unapplied, believed at set T: -13 mm to the left, 26 mm outwards
    lidar = P.Perception(dict(OFF, mount=1.0, angle_scale=1.0), seed=0, set_s=True)
    lidar.mount_error["column"] = (np.zeros(3), np.zeros(3))
    pose = np.array([5.5, 0.0, -0.1, 0.0])
    off = 1e3 * (lidar.scan({"b": {"pose": pose, "size": SIZE}}, ["b"], state(), "column")["b"] - pose)
    assert off[1] == pytest.approx(-13, abs=6) and off[0] == pytest.approx(26, abs=6)


def test_height_line_takes_the_day_off_and_draws_nothing():
    p = P.Perception({"noise": 0.0, "sampling": 0.0, "merge": 0.0, "distortion": 0.0}, 3)
    state = p.rng.bit_generator.state
    p.height = p.height_line()
    assert p.rng.bit_generator.state == state
    pose = np.array([5.7, 0.0, P.GROUND_Z + 0.3, 0.0])
    cs = {"q": np.zeros(8), "slew_direction": 0}
    read = p.measure_block({0: {"pose": pose, "size": np.array([0.9, 0.6, 0.6])}}, 0, cs, "column")
    assert abs(np.polyval(p.height, 5.7)) > 1e-3
    assert abs(read[2] - pose[2]) < 1e-3


@pytest.mark.parametrize("step, left", [(None, P.BACKLASH), (0.62e-3, -0.31e-3)])
def test_encoder_step_is_behind_the_last_move(step, left):
    lidar = P.Perception(dict(OFF, direction=1.0), seed=0)
    lidar.encoder_step = step
    x, y, *_ = WORLD["target"]["pose"]
    for d in (1.0, -1.0):
        read = lidar.measure_block(WORLD, "target", state(direction=d), "column")
        assert np.arctan2(read[1], read[0]) - np.arctan2(y, x) == pytest.approx(d * left, abs=1e-8)


@pytest.fixture
def lidar_map(tmp_path):
    h, v = np.radians(np.arange(-57, 17, 1.0)), np.radians(np.arange(-55, 51, 5.0))
    H, V = np.meshgrid(h, v, indexing="ij")
    one = dict(dh=-16e-3 * H + 2e-3 * np.sin(9 * H), dv=3e-3 * np.cos(5 * V), dr=0.01 * np.sin(4 * H))
    draws = {f"{k}_draws": np.stack([x, 0.5 * x]) for k, x in one.items()}
    path = tmp_path / "map.npz"
    np.savez(path, h=h, v=v, **one, **draws, encoder_scale=-6e-3, encoder_scale_draws=[-6e-3, 0.0],
             residual_rad=1.8e-3)
    return path


def test_angle_map_round_trip_and_reported_block(lidar_map):
    m = P.AngleMap(lidar_map)
    p = np.random.default_rng(0).uniform((3, -3, -4), (8, 3, 1), (500, 3))
    np.testing.assert_allclose(m.true(m.reported(p)), p, atol=1e-7)
    assert np.linalg.norm(m.reported(p) - p, axis=1).max() > 0.02
    assert P.AngleMap(lidar_map, 1).encoder_scale == 0.0 and P.AngleMap(lidar_map, 3).encoder_scale == 0.0
    block = {"target": WORLD["target"]}  # with rays and without: the same block, reported alike
    still = dict(OFF, mount=1.0, encoder_scale=1.0)
    exact, rays = P.Perception(still, 0, set_s=True), P.Perception(dict(still, noise=1e-3), 0, set_s=True)
    exact.map = rays.map = m
    a, b = (q.measure_block(block, "target", state(), "column") for q in (exact, rays))
    np.testing.assert_allclose(a[:3], b[:3], atol=0.012)  # box fit of a bent block
