"""
Lidar perception error model for the placement sim (issue 363 step 3).

    measure_block(world, block_id, crane_state, mount) -> (x, y, z, yaw) or None
    measure_relative(world, grasped_id, target_id, crane_state, mount) -> (dx, dy, dz, dyaw) or None

One Seyond scan is ray-cast from the TRUE sensor pose with the recorded Robin W pattern, fitted
like blockpose (known-box Huber refine, DBSCAN merge + equal row split), then carried into
world through what the system BELIEVES: encoder q1 (scale, backlash), mount calibration, the
unapplied angle scale and, for the tip, the boom chain FK. Values: wiki
labday_2026-11-18_error_sources.md 4, 6 and lidar_calibration.md.

world: `world.blocks[id]` (or `world[id]`) with `pose` (x, y, z, yaw of the box centre) and
`size` (lx, ly, lz), attributes or keys, in K0_mounting_base; optional `occluder`, an `Occluder`
riding on that block (the gripper on the block in the jaws) that stops rays.
crane_state (attributes or keys): `q` (8 canonical; the rigid plant). Optional: `q_believed`
(encoder read; absent: q), `slew_direction` (+1/-1 last slew, 0 settled; absent: random sign),
`payload_kg` (absent: 0), `tip_pose_true` (4x4 K5 in world; absent: FK of q bent by fk_chain),
`priors` ({id: believed FK pose (x, y, z, yaw)} of the block in the jaws; see _box_fit),
`request` (what the deployed detector is told, see detector.Detector; needed with `detector`).
encoder_scale and direction are added to q_believed's slew here, fk_chain bends the true chain
(tip mount): turn them off if the caller already models them.
Sources: Perception(scales={name: factor}); 0 turns one off, all off returns the truth.
None: the block is out of the field of view or shows < MIN_TOP_POINTS top-face returns.
"""

from __future__ import annotations

import sys
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

# noise, sampling, distortion, merge act on the point cloud; all four off and no occluder skips
# the ray-cast
SOURCES = (
    "noise",
    "sampling",
    "distortion",
    "merge",
    "angle_scale",
    "mount",
    "encoder_scale",
    "direction",
    "fk_chain",
)
MOUNTS = ("column", "tip")

RANGE_NOISE = 0.008  # m per point, measured on the crane (seyond_simulation)
ANGLE_NOISE = 0.5e-3  # rad per point; with RANGE_NOISE ~1 mm frame to frame
# correlated angular errors (x range), the same frame to frame at a fixed pose
SAMPLING = 0.42e-3  # rad, new draw per pattern cell moved; same block < 2 deg 4.4 mm
SAMPLING_CELL = 6.5e-3  # rad, horizontal ray spacing of the Robin W pattern
DISTORTION = 3.0e-3  # rad, smooth angle-map residual; two blocks one scan 11 mm
DISTORTION_LENGTH = 0.17  # rad, its correlation length over the field of view
# alpha (vertical fan), epsilon (horizontal): set S -6.7 / -15.9 permille, unapplied.
# Sign flipped: with the set-S sign, pi in the URDF seyond frame turns static blocks
# against the 11-18 static slope (-11.7 permille/m = +4 k - 15.9)
ANGLE_SCALE = (6.7e-3, 15.9e-3)
ENCODER_SCALE = -4.0e-3  # k: true slew = (1 + k) q1_encoder, not applied
BACKLASH = 0.75e-3  # rad, direction term, fades ~30 s after a stop
# set T residual in moved_with_q1; with k and the angle scale the 11-18 static slope:
# -9.5 rad, +27.2 - 11.7 R tan mm/rad, 4.2 mm per 10 deg at 4.2 m
COLUMN_OFFSET = (-0.0272, 0.0095, 0.0)  # m
# nominal TF (11-16): + the Seyond origin move of set T; static slope 15.4 mm / 10 deg, field 16.3
COLUMN_OFFSET_NOMINAL = (0.0058, -0.0425, -0.004)  # m
MOUNT_ROT_SD = (1.2e-3, 2.5e-3, 2.2e-3)  # rad about parent x y z; phase A, B
TIP_OFFSET_SD = 0.010  # m per axis, tip calibrated against the jaws; assumed
THETA2_GAIN = 0.023  # true/read - 1 about THETA2_PIVOT, elastic tree
THETA2_PIVOT = 0.9  # rad
BOOM_DROOP = (2.8e-3, 0.24e-3)  # rad + rad/m reach, at LOAD_REF
TELESCOPE_BEND = (0.84e-3, 3.3)  # rad/m beyond reach m, at LOAD_REF
LOAD_REF = 880.0  # kg
TOP_BAND = 0.03  # m, top-face slab
MIN_TOP_POINTS = 30
EXTENT_TOL = 0.05  # m; a top this much shorter than the box is cut on one side
DBSCAN_EPS = 0.07  # m, detector.yaml; touching tops closer than this merge
ROW_RECOVERY = 0.75  # of the equal split the joint refine takes back; merge ~7 mm
ROW_TOLERANCE = 0.12  # m, detector.yaml extent_tolerance_m; a cut strip stays
CONE_MARGIN = 0.05  # m around a box for ray culling
REFINE_HUBER = 0.02  # m
FIT_POINTS = 3000  # the refine strides down to about this many returns
AXIS_COST_RATIO = 0.8  # a 90 deg flip from the prior yaw must fit this much better

# moved_with_q1 -> sensor_konsole (crane.urdf.xacro), sensor_konsole -> seyond (set T, 11-18)
KONSOLE = ((0.136, 0.517, 2.565), (-0.025213, 0.421023, 0.017408))
SEYOND = ((0.07678, -0.00181, -0.03714), (1.600809, 0.021887, -0.407292))
# set S, 11-18: where the head really is if the angle scale is real; the crane believed set T
SET_S = ((0.0475, 0.0022, -0.0487), (0.70459, -0.13599, -0.14562, 0.68107))  # xyz m, quat xyzw
# tip: on the inner telescope, back from K5 and above it; boresight down, the 120 deg fan
# tangential, epsilon (-57..14 deg) centred on the vertical in the radial plane
TIP_BACK, TIP_UP = 0.35, 0.10  # m
# run2 c0_b1 at load-off
TIP_REFERENCE_Q = (0.018, 0.697, 0.213, 0.869, 0.681, 1.574, 5.484, 0.188)
GROUND_Z = -1.1407  # m, K0; crane_model.mujoco_plant.GROUND_Z
PATTERN = Path("sensor_simulation/seyond_simulation/scan_mode/robin_w.csv")


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(xyz, rotation):
    t = np.eye(4)
    t[:3, :3] = rotation if np.ndim(rotation) == 2 else _rpy(*rotation)
    t[:3, 3] = xyz
    return t


def _rz(angle):
    return _transform((0, 0, 0), (0, 0, angle))


def _apply(t, points):
    return points @ t[:3, :3].T + t[:3, 3]


@lru_cache(maxsize=1)
def pattern() -> np.ndarray:
    """Robin W ray directions in the driver frame (x forward, y up, z right on the crane)."""
    try:
        from ament_index_python.packages import get_package_share_directory

        path = (
            Path(get_package_share_directory("seyond_simulation"))
            / "scan_mode/robin_w.csv"
        )
    except Exception:
        path = Path(__file__).resolve().parents[4] / PATTERN
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2))
    az, el = np.radians(data[:, 0]), np.pi / 2 - np.radians(data[:, 1])
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


@lru_cache(maxsize=1)
def _block_body():
    """The block with its studs as the scan of the deployed detector meets it."""
    import detector

    return Occluder(detector.block_mesh())


@lru_cache(maxsize=1)
def crane_model():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wire_chain"))
    import harness
    from crane_model.conventions import Tool
    from crane_model.model import CraneModel

    return CraneModel(harness.description_xml(), Tool.PZS100)


def _fk(q, frame_name):
    from crane_model.conventions import Frame

    return (
        crane_model()
        .forward_kinematics(q, Frame.MOUNTING_BASE, Frame[frame_name])
        .as_matrix()
    )


@lru_cache(maxsize=1)
def _tip_mount() -> np.ndarray:
    """Constant K5 -> sensor, built at TIP_REFERENCE_Q so the sensor looks straight down there."""
    k5 = _fk(np.array(TIP_REFERENCE_Q), "TIP")
    radial = np.r_[k5[:2, 3], 0.0] / np.linalg.norm(k5[:2, 3])
    down, eps0 = np.array([0.0, 0.0, -1.0]), np.radians(-21.5)
    x = np.cos(eps0) * down - np.sin(eps0) * radial
    z = np.sin(eps0) * down + np.cos(eps0) * radial
    world = _transform(
        k5[:3, 3] - TIP_BACK * radial + (0, 0, TIP_UP), np.c_[x, np.cross(z, x), z]
    )
    return np.linalg.inv(k5) @ world


def _angles(points):
    """Angles alpha (vertical fan on the crane), epsilon (horizontal) of sensor-frame points."""
    return (
        np.arctan2(points[:, 1], points[:, 0]),
        np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])),
    )


def _directions(alpha, eps):
    return np.c_[np.cos(eps) * np.cos(alpha), np.cos(eps) * np.sin(alpha), np.sin(eps)]


def _angle_scale(points, scale):
    """Seyond intrinsic angle map pi (lidar_calibration.md), points in the sensor frame."""
    alpha, eps = _angles(points)
    return np.linalg.norm(points, axis=1)[:, None] * _directions(
        alpha * (1 + scale * ANGLE_SCALE[0]), eps * (1 + scale * ANGLE_SCALE[1])
    )


def _field(container, key, default=KeyError):
    if isinstance(container, dict):
        value = container.get(key, default)
    else:
        value = getattr(container, key, default)
    if value is KeyError:
        raise KeyError(key)
    return value


def _block(world, block_id):
    blocks = world.blocks if hasattr(world, "blocks") else world
    entry = blocks[block_id]
    return np.asarray(_field(entry, "pose"), float), np.asarray(
        _field(entry, "size"), float
    )


def _occluder(world, block_id):
    blocks = world.blocks if hasattr(world, "blocks") else world
    return _field(blocks[block_id], "occluder", None)


class AngleMap:
    """--lidar-map: the crane's measured map, reported point -> true point (sensor frame), knots over
    epsilon (h) and alpha (v). `draw`: one of the map's own redraws, with the slew scale fitted beside it."""

    def __init__(self, path, draw=None):
        z = np.load(path)
        own = "" if draw is None else "_draws"
        pick = (lambda x: x) if draw is None else (lambda x: x[draw % len(x)])
        self.h, self.v = z["h"], z["v"]
        self.table = np.stack([pick(z[k + own]) for k in ("dh", "dv", "dr")], -1).astype(float)
        self.encoder_scale = float(pick(z["encoder_scale" + own]))
        self.residual = float(z["residual_rad"])  # smooth distortion left over

    def look(self, eps, alpha):
        """dh, dv (rad), dr (m) at a reported direction; outside the map its nearest value."""
        out, i, a = 0.0, [], []
        for x, k in ((eps, self.h), (alpha, self.v)):
            j = np.clip(np.searchsorted(k, x) - 1, 0, len(k) - 2)
            i.append(j)
            a.append(np.clip((x - k[j]) / (k[j + 1] - k[j]), 0.0, 1.0))
        for m in (0, 1):
            for n in (0, 1):
                w = (a[0] if m else 1 - a[0]) * (a[1] if n else 1 - a[1])
                out = out + w[:, None] * self.table[i[0] + m, i[1] + n]
        return out.T

    def true(self, points):
        alpha, eps = _angles(points)
        dh, dv, dr = self.look(eps, alpha)
        return (np.linalg.norm(points, axis=1) + dr)[:, None] * _directions(alpha + dv, eps + dh)

    def reported(self, points):
        """Inverse of `true`, by iteration (the map bends by under 0.1 rad/rad)."""
        alpha, eps = _angles(points)
        a, e = alpha, eps
        for _ in range(12):
            dh, dv, dr = self.look(e, a)
            a, e = alpha - dv, eps - dh
        dh, dv, dr = self.look(e, a)
        return (np.linalg.norm(points, axis=1) - dr)[:, None] * _directions(a, e)


def _corners(pose, size):
    signs = np.array(
        [[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float
    )
    return _apply(_transform(pose[:3], (0, 0, pose[3])), signs * size / 2)


def _pose_of(corners, yaw_ref):
    """Centre and yaw of a (distorted) box from its 8 corners in _corners order."""
    edge = corners[4] - corners[0]
    return np.r_[corners.mean(0), _unwrap(np.arctan2(edge[1], edge[0]), yaw_ref)]


def _unwrap(yaw, ref, period=np.pi):
    return ref + (yaw - ref + period / 2) % period - period / 2


def _raycast(origin, dirs, boxes):
    """Nearest hit range and box index per ray; boxes = [(pose, size)]."""
    best = np.full(len(dirs), np.inf)
    index = np.full(len(dirs), -1)
    for i, (pose, size) in enumerate(boxes):
        to_box = _rz(-pose[3])[:3, :3]
        o = to_box @ (origin - pose[:3])
        d = dirs @ to_box.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-size / 2 - o) / d, (size / 2 - o) / d
        near = np.nanmax(np.minimum(t1, t2), axis=1)
        far = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (far >= near) & (near > 0) & (near < best)
        best[hit], index[hit] = near[hit], i
    return best, index


class Occluder:
    """Meshes fixed to a block that stop rays: [(vertices, faces)] in the block frame (centre,
    x along its yaw, z up). Their own returns are dropped, as blockpose's self-filter does."""

    def __init__(self, parts):
        import mujoco

        spec = mujoco.MjSpec()
        for k, (vert, face) in enumerate(parts):
            spec.add_mesh(name=f"m{k}", uservert=np.ravel(vert).tolist(),
                          userface=np.ravel(face).tolist())
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}")
        self.mj, self.model = mujoco, spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)

    def ranges(self, origin, dirs, pose):
        """Range to the first hit per ray, inf where none; the block at `pose`."""
        to_box = _rz(-pose[3])[:3, :3]
        local = np.ascontiguousarray(np.reshape(dirs, (-1, 3)) @ to_box.T, float)
        geom, dist = np.zeros(len(local), np.int32), np.zeros(len(local))
        self.mj.mj_multiRay(self.model, self.data, to_box @ (origin - pose[:3]),
                            local.ravel(), None, 1, -1, geom, dist, None, len(local), 1e3)
        return np.where(geom >= 0, dist, np.inf)


def _occluded(origin, dirs, occluders):
    """Nearest occluder range per ray; occluders = [(Occluder, block pose)]."""
    out = np.full(len(dirs), np.inf)
    for occluder, pose in occluders:
        out = np.minimum(out, occluder.ranges(origin, dirs, pose))
    return out


def _min_area_yaw(xy):
    from scipy.spatial import ConvexHull

    hull = xy[ConvexHull(xy).vertices]
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    best = (np.inf, 0.0)
    for angle in np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2):
        c, s = np.cos(angle), np.sin(angle)
        u, v = xy @ (c, s), xy @ (-s, c)
        area = np.ptp(u) * np.ptp(v)
        if area < best[0]:
            best = (area, angle)
    return best[1]


def _top(points):
    return points[points[:, 2] > np.percentile(points[:, 2], 99) - TOP_BAND]


def _edges(top, axis, length, free, z):
    """Extent of the top along `axis`; for a top shorter than the box, whether `free(xy, z)`
    saw free space just outside its low and high edge, else None."""
    low, high = np.percentile(top[:, :2] @ axis, (1, 99))
    if high - low >= length - EXTENT_TOL:
        return low, high, None
    across = np.mean(top[:, :2], 0) - (np.mean(top[:, :2], 0) @ axis) * axis
    return low, high, [
        free(across + (edge + sign * 0.05) * axis, z) for edge, sign in ((low, -1), (high, 1))
    ]


def _box_fit(points, size, yaw_ref, free, fk_prior=None):
    """
    Fit the known box to the returns of one block.

    Min-area rectangle on the top face, extents, then the known box refined from both
    axis assignments (near ties go to the prior yaw). A top shorter than the box is
    anchored on the edge whose outside `free(xy, z)` saw as free space; the other is cut
    by an occluder or the field of view. Cut on both sides, the returns fix nothing along
    that axis: with `fk_prior` (x, y, z, yaw, the FK pose of a block in the jaws; blockpose
    pose_priors.fk) the box takes the prior there, moved just enough to hold the returns.
    """
    top = _top(points)
    if len(top) < MIN_TOP_POINTS:
        return None
    angle = _min_area_yaw(top[:, :2])
    z = np.median(top[:, 2])
    best = None
    for long_axis in (0, 1):
        axes = [np.array([np.cos(a), np.sin(a)]) for a in (angle, angle + np.pi / 2)]
        nominal = (size[1], size[0]) if long_axis else (size[0], size[1])
        centre = np.zeros(2)
        for axis, length in zip(axes, nominal):
            low, high, outside = _edges(top, axis, length, free, z)
            mid = (low + high) / 2
            if outside and outside[0] and not outside[1]:
                mid = low + length / 2
            elif outside and outside[1] and not outside[0]:
                mid = high - length / 2
            centre += mid * axis
        seed = np.r_[
            centre, z - size[2] / 2, _unwrap(angle + long_axis * np.pi / 2, yaw_ref)
        ]
        fit = _refine(points[:: 1 + len(points) // FIT_POINTS], seed, size)
        prior = abs(_unwrap(fit.x[3], yaw_ref) - yaw_ref) < np.pi / 4
        if (
            best is None
            or fit.cost < AXIS_COST_RATIO * best.cost
            or (prior and fit.cost < best.cost / AXIS_COST_RATIO)
        ):
            best = fit
    fit = np.r_[best.x[:3], _unwrap(best.x[3], yaw_ref)]
    for k in (0, 1) if fk_prior is not None else ():
        axis = np.array([np.cos(fit[3] + k * np.pi / 2), np.sin(fit[3] + k * np.pi / 2)])
        low, high, outside = _edges(top, axis, size[k], free, z)
        if outside is not None and not any(outside):
            along = np.clip(fk_prior[:2] @ axis, high - size[k] / 2, low + size[k] / 2)
            fit[:2] += (along - fit[:2] @ axis) * axis
    return fit


def _refine(points, seed, size):
    """Huber point-to-surface fit of the known box over x, y, z, yaw (blockpose refine_poses)."""
    from scipy.optimize import least_squares

    def residual(pose):
        c, s = np.cos(pose[3]), np.sin(pose[3])
        local = points - pose[:3]
        local = np.c_[
            c * local[:, 0] + s * local[:, 1],
            -s * local[:, 0] + c * local[:, 1],
            local[:, 2],
        ]
        q = np.abs(local) - size / 2
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)

    return least_squares(
        residual, seed, loss="huber", f_scale=REFINE_HUBER, x_scale=0.01
    )


def _row_split(own, own_fit, merged, size):
    """Tile a merged strip into equal block lengths (blockpose split_touching_rows)."""
    if not merged:
        return own_fit
    union = _top(np.vstack([own] + merged))
    towards = np.mean(union[:, :2], 0) - own_fit[:2]
    axes = [
        np.array([np.cos(own_fit[3] + a), np.sin(own_fit[3] + a)])
        for a in (0, np.pi / 2)
    ]
    k = int(abs(towards @ axes[1]) > abs(towards @ axes[0]))
    along = union[:, :2] @ axes[k]
    low, high = np.percentile(along, (1, 99))
    count = len(merged) + 1
    if abs(high - low - count * size[k]) > ROW_TOLERANCE:
        return own_fit
    centres = low + (np.arange(count) + 0.5) * (high - low) / count
    tile = centres[np.argmin(np.abs(centres - own_fit[:2] @ axes[k]))]
    shifted = own_fit.copy()
    shifted[:2] += (1 - ROW_RECOVERY) * (tile - own_fit[:2] @ axes[k]) * axes[k]
    return shifted


class Perception:
    """One calibration instance: the mount errors are drawn once, the scan noise per call."""

    detector = None  # detector.Detector: replaces box fit, row split and sampling error
    map = None  # --lidar-map: AngleMap, in place of the angle scale; distortion: its residual
    encoder_step = None  # --encoder-step: rad, left less right, encoder behind; None: BACKLASH ahead
    height = None  # --lidar-height-once: (slope, offset) over reach, taken off every height

    def __init__(self, scales=None, seed=None, column_offset=COLUMN_OFFSET, set_s=False):
        """set_s: the column head truly at SET_S, in place of set T moved by column_offset."""
        unknown = set(scales or {}) - set(SOURCES)
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}, known {SOURCES}")
        self.scales = {name: 1.0 for name in SOURCES}
        self.scales.update(scales or {})
        self.set_s = set_s
        self.rng = np.random.default_rng(seed)  # int or run_wall's Generator
        self.mount_error = {  # translation, rotation vector in the sensor's parent frame
            "column": (np.zeros(3) if set_s else np.array(column_offset), self.rng.normal(0.0, MOUNT_ROT_SD)),
            "tip": (
                self.rng.normal(0.0, TIP_OFFSET_SD, 3),
                self.rng.normal(0.0, MOUNT_ROT_SD),
            ),
        }
        modes = 64
        self.distortion = (
            self.rng.normal(0.0, 1 / DISTORTION_LENGTH, (2, modes, 2)),
            self.rng.uniform(0.0, 2 * np.pi, (2, modes)),
        )
        self.seed = int(self.rng.integers(2**31))

    def _scale(self, name):
        return float(self.scales[name])

    def _sensor_poses(self, crane_state, mount):
        """Return the true and the believed sensor pose in world."""
        q = np.asarray(_field(crane_state, "q"), float)
        believed = np.array(_field(crane_state, "q_believed", q), float)
        k = ENCODER_SCALE if self.map is None else self.map.encoder_scale
        believed[0] /= 1 + self._scale("encoder_scale") * k
        direction = _field(crane_state, "slew_direction", None)
        if direction is None:
            direction = self.rng.choice((-1.0, 1.0))
        step = BACKLASH if self.encoder_step is None else -0.5 * self.encoder_step
        believed[0] += self._scale("direction") * step * direction
        from scipy.spatial.transform import Rotation

        offset, rotvec = (
            self._scale("mount") * e for e in self.mount_error.get(mount, (0, 0))
        )
        error = _transform(
            offset, Rotation.from_rotvec(rotvec * np.ones(3)).as_matrix()
        )
        true_nominal = None
        if mount == "column":
            nominal = _transform(*KONSOLE) @ _transform(*SEYOND)
            true_parent, believed_parent = _rz(q[0]), _rz(believed[0])
            if self.set_s and self._scale("mount"):
                head = _transform(SET_S[0], Rotation.from_quat(SET_S[1]).as_matrix())
                if self._scale("mount") != 1.0:  # that share of the way from set T
                    told = _transform(*SEYOND)
                    turn = Rotation.from_matrix(told[:3, :3].T @ head[:3, :3]).as_rotvec() * self._scale("mount")
                    head = _transform(told[:3, 3] + self._scale("mount") * (head[:3, 3] - told[:3, 3]),
                                      told[:3, :3] @ Rotation.from_rotvec(turn).as_matrix())
                true_nominal = _transform(*KONSOLE) @ head
        elif mount == "tip":
            nominal = _tip_mount()
            true_parent = _field(crane_state, "tip_pose_true", None)
            if true_parent is None:
                bent = q.copy()
                bent[1:3] += self._deflection(q, _field(crane_state, "payload_kg", 0.0))
                true_parent = _fk(bent, "TIP")
            believed_parent = _fk(believed, "TIP")
        else:
            raise ValueError(f"mount {mount!r}, expected one of {MOUNTS}")
        true_nominal = nominal if true_nominal is None else true_nominal
        return true_parent @ error @ true_nominal, believed_parent @ nominal

    def _deflection(self, q, payload_kg):
        """Return true - read theta2, theta3 of the real chain: boom gain, payload droop."""
        scale = self._scale("fk_chain")
        if not scale:
            return np.zeros(2)
        reach = np.linalg.norm(_fk(q, "TCP")[:2, 3])
        load = payload_kg / LOAD_REF
        boom = load * (BOOM_DROOP[0] + BOOM_DROOP[1] * reach)
        telescope = load * TELESCOPE_BEND[0] * max(reach - TELESCOPE_BEND[1], 0.0)
        return scale * np.array(
            [
                THETA2_GAIN * (q[1] - THETA2_PIVOT) - boom * _lift_sign(1),
                -telescope * _lift_sign(2),
            ]
        )

    def scan(self, world, block_ids, crane_state, mount):
        """Estimated centre poses (x, y, z, yaw) of `block_ids` from one scan, None if unseen."""
        true_sensor, believed_sensor = self._sensor_poses(crane_state, mount)
        blocks = {bid: _block(world, bid) for bid in _ids(world)}
        if self.detector is not None:
            request, out = _field(crane_state, "request"), {}
            for bid in block_ids:
                points = self._returns(world, blocks, bid, true_sensor, request["mode"])
                if self.map is None:
                    points = _angle_scale(points, self._scale("angle_scale"))
                out[bid] = self.detector(
                    _apply(believed_sensor, points), believed_sensor[:3, 3], request)
            return out
        cloud = any(
            self._scale(s) for s in ("noise", "sampling", "distortion", "merge")
        ) or any(_occluder(world, b) is not None for b in blocks)
        to_true = true_sensor @ np.linalg.inv(believed_sensor)  # the fit runs in the true frame
        priors = {}
        for bid, p in (_field(crane_state, "priors", None) or {}).items():
            p = np.asarray(p, float)
            priors[bid] = np.r_[_apply(to_true, p[None, :3])[0],
                                p[3] + np.arctan2(to_true[1, 0], to_true[0, 0])]
        estimates = (
            self._fit_scan(blocks, block_ids, true_sensor, world, priors)
            if cloud
            else self._exact(blocks, block_ids, true_sensor)
        )
        out = {}
        to_sensor = np.linalg.inv(true_sensor)
        for bid in block_ids:
            if estimates[bid] is None:
                out[bid] = None
                continue
            pose, size = blocks[bid]
            corners = _apply(to_sensor, _corners(estimates[bid], size))
            if self.map is not None:
                corners = corners if cloud else self.map.reported(corners)
            elif self._scale("angle_scale"):
                corners = _angle_scale(corners, self._scale("angle_scale"))
            out[bid] = _pose_of(_apply(believed_sensor, corners), pose[3])
        return out

    def _exact(self, blocks, block_ids, true_sensor):
        """No point cloud: the true pose if a ray of the pattern passes within 1 deg."""
        out = {}
        for bid in block_ids:
            local = _apply(np.linalg.inv(true_sensor), blocks[bid][0][None, :3])[0]
            seen = np.max(pattern() @ (local / np.linalg.norm(local))) > np.cos(
                np.radians(1.0)
            )
            out[bid] = blocks[bid][0].copy() if seen else None
        return out

    @staticmethod
    def _free(origin, sensor, point, others, occluders=()):
        """Return whether the sensor sees `point` (in its pattern, no other box or occluder in
        front)."""
        towards = point - origin
        distance = np.linalg.norm(towards)
        local = sensor[:3, :3].T @ (towards / distance)
        if np.max(pattern() @ local) < np.cos(SAMPLING_CELL):
            return False
        ray = towards[None] / distance
        if occluders and _occluded(origin, ray, occluders)[0] < distance:
            return False
        return not others or _raycast(origin, ray, others)[0][0] > distance

    def _distort(self, keep):
        """Beam directions the sensor fires for the pattern rays `keep` (sensor frame)."""
        scale = self._scale("distortion")
        rays = pattern()[keep]
        if self.map is not None:
            rays = self.map.true(rays)
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            scale *= self.map.residual / DISTORTION
        if not scale:
            return rays
        if not hasattr(self, "_delta"):
            alpha, eps = _angles(pattern())
            waves, phases = self.distortion
            amplitude = DISTORTION * np.sqrt(2 / waves.shape[1])
            self._delta = [
                amplitude * np.cos(np.c_[alpha, eps] @ waves[i].T + phases[i]).sum(1)
                for i in range(2)
            ]
        alpha, eps = _angles(rays)
        return _directions(
            alpha + scale * self._delta[0][keep], eps + scale * self._delta[1][keep]
        )

    def _short(self, keep):
        """Range the sensor reports short of the true one, per pattern ray (--lidar-map)."""
        if self.map is None:
            return 0.0
        alpha, eps = _angles(pattern()[keep])
        return self.map.look(eps, alpha)[2]

    def _sampling(self, block_id, local_centre):
        """Pattern-phase error of one block: a fresh draw per SAMPLING_CELL of its bearing."""
        alpha, eps = _angles(local_centre[None])
        key = (
            f"{self.seed}/{block_id}/{round(alpha[0] / SAMPLING_CELL)}/"
            f"{round(eps[0] / SAMPLING_CELL)}"
        )
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        error = rng.normal(0.0, SAMPLING * np.linalg.norm(local_centre), 3)
        return self._scale("sampling") * np.r_[error, 0.0]

    def _fit_scan(self, blocks, block_ids, true_sensor, world, priors):
        origin = true_sensor[:3, 3]
        dirs_world = pattern() @ true_sensor[:3, :3].T
        ids = list(blocks)
        keep = np.zeros(len(dirs_world), bool)
        wanted = set(block_ids) | {
            other
            for bid in block_ids
            for other in ids
            if np.linalg.norm(blocks[other][0][:2] - blocks[bid][0][:2]) < 1.5
        }
        for bid in wanted:
            pose, size = blocks[bid]
            towards = pose[:3] - origin
            distance = np.linalg.norm(towards)
            radius = np.linalg.norm(size) / 2 + CONE_MARGIN
            if distance <= radius:
                keep[:] = True
                continue
            keep |= dirs_world @ (towards / distance) > np.cos(
                np.arcsin(radius / distance)
            )
        dirs = dirs_world[keep]
        fired = self._distort(keep) @ true_sensor[:3, :3].T
        noise = self._scale("noise")
        fired = fired + self.rng.normal(0.0, noise * ANGLE_NOISE, fired.shape)
        ranges, hit = _raycast(origin, fired, [blocks[b] for b in ids])
        occluders = [(o, blocks[b][0]) for b in ids if (o := _occluder(world, b)) is not None]
        if occluders:
            seen = np.flatnonzero(hit >= 0)
            hit[seen[_occluded(origin, fired[seen], occluders) < ranges[seen]]] = -1
        points = (
            origin
            + dirs
            * (ranges - self._short(keep)
               + self.rng.normal(0.0, noise * RANGE_NOISE, len(ranges)))[:, None]
        )
        clouds = {b: points[hit == i] for i, b in enumerate(ids)}
        tops = {b: _top(c) for b, c in clouds.items() if len(c) >= MIN_TOP_POINTS}
        out = {}
        for bid in block_ids:
            pose, size = blocks[bid]
            free = lambda xy, z, bid=bid: self._free(  # noqa: E731
                origin, true_sensor, np.r_[xy, z], [blocks[b] for b in ids if b != bid],
                occluders,
            )
            fit = (
                _box_fit(clouds[bid], size, pose[3], free, priors.get(bid))
                if len(clouds[bid])
                else None
            )
            if fit is not None and self._scale("merge"):
                merged = [
                    clouds[b]
                    for b in tops
                    if b != bid and bid in tops and _touching(tops[bid], tops[b])
                ]
                split = _row_split(clouds[bid], fit, merged, size)
                fit = fit + self._scale("merge") * (split - fit)
            if fit is not None and self._scale("sampling"):
                local = _apply(np.linalg.inv(true_sensor), fit[None, :3])[0]
                fit = fit + self._sampling(bid, local)
            out[bid] = fit
        return out

    def _returns(self, world, blocks, block_id, true_sensor, mode):
        """Every return of one scan, sensor frame: blocks with studs, ground, jaws. With the measured
        clutter (block in the jaws) the jaws' meshes only shade within its reach of the block."""
        import detector as D

        origin, rotation = true_sensor[:3, 3], true_sensor[:3, :3]
        noise, rays = self._scale("noise"), pattern()
        fired = self._distort(slice(None))
        bend = fired - rays
        fired = fired + self.rng.normal(0.0, noise * ANGLE_NOISE, fired.shape)
        fired /= np.linalg.norm(fired, axis=1)[:, None]
        dirs = fired @ rotation.T

        def cast(body, pose, radius):
            towards = pose[:3] - origin
            distance = np.linalg.norm(towards)
            near = np.flatnonzero(dirs @ (towards / distance) > np.sqrt(
                max(0.0, 1 - (radius / distance) ** 2)))
            return near, body.ranges(origin, dirs[near], pose)

        with np.errstate(divide="ignore"):
            normal, offset = getattr(world, "ground", ((0.0, 0.0, 1.0), GROUND_Z))
            ranges = (offset - np.dot(normal, origin)) / (dirs @ normal)
        ranges[ranges <= 0.0] = np.inf
        for pose, _ in blocks.values():
            near, r = cast(_block_body(), pose, 0.65)
            ranges[near] = np.minimum(ranges[near], r)
        solid, clutter = ranges.copy(), None
        for bid, (pose, _) in blocks.items():
            jaws = _occluder(world, bid)
            if jaws is None:
                continue
            near, r = cast(jaws, pose, 1.8)
            hit = r < ranges[near]
            near, r = near[hit], r[hit]
            if bid == block_id and mode == "GRASPED" and self.detector.clutter is not None:
                place = np.linalg.inv(D.level(pose))
                at = _apply(place, origin + dirs[near] * r[:, None])
                r = np.where(D.surface_distance(at) < D.CLUTTER_REACH, np.inf, r)
                table = self.detector.clutter
                if self.detector.by_view or getattr(jaws, "donor", None) is None:  # one per grasp
                    pick = zlib.crc32(f"{self.seed}/{bid}/clutter".encode()) % D.DONORS
                    jaws.donor = table.candidates(pose, origin)[pick]
                clutter = table.place(pose, origin, jaws.rails, jaws.donor)
            ranges[near] = r
        ranges[np.isinf(ranges)] = np.nan
        short = self._short(slice(None))
        points = rays * (ranges - short + self.rng.normal(0.0, noise * RANGE_NOISE, len(rays)))[:, None]
        if clutter is not None:
            local = (clutter - origin) @ rotation
            distance = np.linalg.norm(local, axis=1)
            from scipy.spatial import cKDTree

            gap, ray = cKDTree(fired).query(local / distance[:, None])
            keep = (gap < SAMPLING_CELL) & (distance < solid[ray] + 0.03)  # else behind something
            order = np.argsort(distance)
            order = order[keep[order]]
            ray, first = np.unique(ray[order], return_index=True)  # one return per ray
            i = order[first]
            points[ray] = local[i] - bend[ray] * distance[i, None]
            if self.map is not None:
                points[ray] -= rays[ray] * short[ray, None]
        return points[np.isfinite(points).all(1)]

    def height_line(self):
        """This day's height error of a block on the ground in front of the column, line over reach m."""
        reach, size = np.arange(4.0, 7.3, 0.4), np.array([0.9, 0.6, 0.6])
        state, scales, detector = self.rng.bit_generator.state, self.scales, self.detector
        self.scales = {**scales, "noise": 0.0, "sampling": 0.0, "merge": 0.0}
        self.detector = None
        error = []
        for x in reach:
            pose = np.array([x, 0.0, GROUND_Z + size[2] / 2, 0.0])
            cs = {"q": np.zeros(8), "slew_direction": 0}
            error.append(self.scan({0: {"pose": pose, "size": size}}, [0], cs, "column")[0][2] - pose[2])
        self.rng.bit_generator.state, self.scales, self.detector = state, scales, detector
        return np.polyfit(reach, error, 1)

    def measure_block(self, world, block_id, crane_state, mount):
        """Estimated (x, y, z, yaw) of one block in world, through the believed slew/FK and the
        mount calibration, as the BT reads it."""
        estimate = self.scan(world, [block_id], crane_state, mount)[block_id]
        if estimate is None:
            return None
        truth, _ = _block(world, block_id)
        if self.height is not None:
            estimate = np.array(estimate)
            estimate[2] -= np.polyval(self.height, np.hypot(*estimate[:2]))
        return _add(truth, estimate - truth)

    def measure_relative(self, world, grasped_id, target_id, crane_state, mount):
        """Grasped minus target (dx, dy, dz, dyaw) in world axes, both from one scan."""
        estimates = self.scan(world, [grasped_id, target_id], crane_state, mount)
        if estimates[grasped_id] is None or estimates[target_id] is None:
            return None
        pose_g, pose_t = _block(world, grasped_id)[0], _block(world, target_id)[0]
        error = (estimates[grasped_id] - pose_g) - (estimates[target_id] - pose_t)
        return _add(pose_g - pose_t, error)


def _add(pose, error):
    out = np.asarray(pose, float) + error
    out[3] = pose[3] + (error[3] + np.pi / 2) % np.pi - np.pi / 2
    return out


def _ids(world):
    return list((world.blocks if hasattr(world, "blocks") else world).keys())


def _touching(a, b):
    """DBSCAN link: some top return of a within DBSCAN_EPS of one of b, tops level."""
    if abs(np.median(a[:, 2]) - np.median(b[:, 2])) > TOP_BAND:
        return False
    from scipy.spatial import cKDTree

    return bool(
        np.isfinite(cKDTree(b).query(a, distance_upper_bound=DBSCAN_EPS)[0]).any()
    )


@lru_cache(maxsize=2)
def _lift_sign(joint):
    """+1 when a positive step of `joint` raises the TCP: the droop lowers it unseen."""
    q = np.array(TIP_REFERENCE_Q)
    step = q.copy()
    step[joint] += 1e-3
    return float(np.sign(_fk(step, "TCP")[2, 3] - _fk(q, "TCP")[2, 3]))


_default = None


def configure(scales=None, seed=None, nominal_tf=False, set_s=False) -> Perception:
    """Replace the module instance the two functions below use."""
    global _default
    offset = COLUMN_OFFSET_NOMINAL if nominal_tf else COLUMN_OFFSET
    _default = Perception(scales, seed, offset, set_s)
    return _default


def measure_block(world, block_id, crane_state, mount):
    return (_default or configure()).measure_block(world, block_id, crane_state, mount)


def measure_relative(world, grasped_id, target_id, crane_state, mount):
    return (_default or configure()).measure_relative(
        world, grasped_id, target_id, crane_state, mount
    )
