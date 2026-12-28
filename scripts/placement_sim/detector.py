"""
The crane's block detector on the simulated scan (--detector; perception.Perception.detector).

Detector(folder, clutter, settings): `folder` holds the core (`_core*.so`, blockpose's binding) and the
node's parameters (`detector.yaml`); another version is another folder, single values are `settings`
{name: value} ("filter." in front: gripper filter). Around the core: what the node does (crop, gripper
filter, priors, free space from all returns) and the world model's choice (nearest in the prior's window).
Clutter: returns at the jaws measured in the air on 18 Nov (csv: donor, recording, bearing_deg, near,
dx, y, dz in m), in the block's frame (x along it, lidar at y < 0), dx and dz from the lower rail frame.
Poses are 4x4 in K0 as the crane believes them; the core gets world coordinates (site bounds).
"""

import csv
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

K0_IN_WORLD = np.array(
    [[-1.0, 0, 0, -6.939], [0, -1.0, 0, 0.350], [0, 0, 1.0, 1.141], [0, 0, 0, 1]]
)  # world.K0_IN_WORLD, truck yawed pi
SIZE = np.array([0.9, 0.6, 0.6])
STUD = (0.0743, 0.0372, 0.0492)  # m, half base, half top, height; fitted to the scans of 18 Nov (gap/)
CLUTTER_REACH = 0.25  # m off the block: the table's reach
DONORS = 3  # recorded scans closest in view angle a grasp draws from
MATCH = (0.35, 0.70, 0.25)  # m, rad, least score; world model selectRefineMatch
REQUEST = {  # the orchestrator's prior: source, weight; PLACED: a block just set down
    "GRASPED": ("seed+fk", 0.35),
    "PLACED": ("seed+endface+registered_block:b", 0.35),
    "BLOCK": ("endface+registered_block:b", 0.20),
}


def transform(xyz, rotation):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, xyz
    return t


def level(pose):
    """4x4 of a block at (x, y, z, yaw)."""
    return transform(pose[:3], Rotation.from_euler("z", pose[3]).as_matrix())


def surface_distance(p):
    """Distance to the block's box, points in its frame."""
    d = np.abs(p) - SIZE / 2
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def block_mesh():
    """Box with six studs, block frame: [(vertices, faces)] as perception.Occluder takes them."""
    def frustum(b, t, z0, z1, x=0.0, y=0.0):
        v = [(sx * s[0] + x, sy * s[1] + y, z) for s, z in ((b, z0), (t, z1))
             for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        f += [q for i in range(4) for j in [(i + 1) % 4] for q in ((i, j, j + 4), (i, j + 4, i + 4))]
        return np.array(v), np.array(f)

    h, (b, t, z) = SIZE / 2, STUD
    return [frustum(h[:2], h[:2], -h[2], h[2])] + [
        frustum((b, b), (t, t), h[2] - 0.01, h[2] + z, x, y)
        for x in (-0.3, 0.0, 0.3) for y in (-0.15, 0.15)]


@lru_cache(maxsize=1)
def load_core(path):
    """blockpose's binding; its types register once per process: one version at a time."""
    if "_core" in sys.modules:
        raise RuntimeError("detector: another core is loaded")
    spec = importlib.util.spec_from_file_location("_core", path)
    core = sys.modules["_core"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


class Clutter:
    """The measured returns at the jaws, one donor scan per grasp."""

    def __init__(self, path, leave_out=()):
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["recording"] not in leave_out]
        self.donors = {}
        for name in dict.fromkeys(r["donor"] for r in rows):
            own = [r for r in rows if r["donor"] == name]
            self.donors[name] = (
                float(own[0]["bearing_deg"]),
                np.array([int(r["near"]) for r in own], bool),
                np.array([[float(r[k]) for k in ("dx", "y", "dz")] for r in own]),
            )

    @staticmethod
    def view(pose, origin):
        """Turn to the block's frame with the lidar at y < 0 (1 or -1: the block is the same turned by
        pi) and the lidar's angle off the long side's normal, deg."""
        x, y, _ = Rotation.from_euler("z", -pose[3]).as_matrix() @ (origin - pose[:3])
        turn = -1.0 if y > 0 else 1.0
        return turn, np.degrees(np.arctan2(turn * x, -turn * y))

    def candidates(self, pose, origin):
        """The DONORS recorded scans closest in view angle, either end."""
        angle = abs(self.view(pose, origin)[1])
        return sorted(self.donors, key=lambda n: abs(abs(self.donors[n][0]) - angle))[:DONORS]

    def place(self, pose, origin, rails, donor):
        """World points round a block at (x, y, z, yaw), jaws' lower rail frames at `rails` (block
        frame); mirrored if the donor was seen from the other end."""
        turn, bearing = self.view(pose, origin)
        seen, near, p = self.donors[donor]
        rails = np.asarray(rails) * (turn, turn, 1.0)
        rails = rails[np.argsort(rails[:, 1])]  # near, far
        out = p * (np.sign(bearing * seen) or 1.0, 1.0, 1.0)
        out[:, [0, 2]] += np.where(near[:, None], rails[0, [0, 2]], rails[1, [0, 2]])
        return level(pose)[:3, :3].dot((out * (turn, turn, 1.0)).T).T + pose[:3]


class Detector:
    by_view = False  # --clutter-by-view: donor scan by the view of each reading, not of the pickup

    def __init__(self, folder, clutter=None, settings=None, leave_out=()):
        folder = Path(folder)
        self.core = load_core(str(next(folder.glob("_core*.so"))))
        node = yaml.safe_load((folder / "detector.yaml").read_text())
        self.node = node["concrete_block_detector"]["ros__parameters"]
        self.clutter = None if clutter is None else Clutter(clutter, leave_out)
        self.params = self.core.DetectionParameters()
        self.filter = self.core.Pzs100SelfFilterParameters()
        own = self.node["gripper_self_filter"]
        given = {k: v for k, v in self.node["detector"].items() if hasattr(self.params, k) and v != []}
        given |= {f"filter.{k}": v for k, v in own.items() if hasattr(self.filter, k)}
        for name, value in (given | (settings or {})).items():
            target = self.filter if name.startswith("filter.") else self.params
            name = name.removeprefix("filter.")
            if not hasattr(target, name):
                raise ValueError(f"detector: unknown setting {name}")
            setattr(target, name, value)

    def __call__(self, points, origin, request):
        """Block pose (x, y, z, yaw) in K0 or None. points: all returns, K0 as believed; request:
        prior (4x4), mode GRASPED | PLACED | BLOCK, k8 (4x4), rails [(K9, K10), (K11, K12)] (4x4)."""
        found = self.world(
            points @ K0_IN_WORLD[:3, :3].T + K0_IN_WORLD[:3, 3],
            K0_IN_WORLD[:3, :3] @ origin + K0_IN_WORLD[:3, 3],
            [(K0_IN_WORLD @ a, K0_IN_WORLD @ b) for a, b in request["rails"]],
            K0_IN_WORLD @ request["k8"],
            K0_IN_WORLD @ request["prior"],
            request["mode"],
        )
        i = self.choose(found, K0_IN_WORLD @ request["prior"])
        if i is None:
            return None
        pose = np.linalg.inv(K0_IN_WORLD) @ self.pose(found["poses"][i])
        return np.r_[pose[:3, 3], np.arctan2(pose[1, 0], pose[0, 0])]

    @staticmethod
    def pose(found):
        return transform(found["position"], found["rotation"])

    def world(self, points, origin, rails, k8, prior, mode):
        """The node's request path in world coordinates: every answer of the core."""
        a = lambda x: np.ascontiguousarray(np.asarray(x, float))  # noqa: E731
        bounds = self.node["scene_bounds"]
        cut = points[((points >= bounds["min_m"]) & (points <= bounds["max_m"])).all(1)]
        cut = self.core.filter_pzs100_gripper(
            a(cut), a([p[:3, 3] for p, _ in rails]), a([r[:3, 3] for _, r in rails]),
            a([p[:3, :3] for p, _ in rails]), a([[0, 0, 1.0]] * 2), self.filter)["points"]
        fk = self.node["pose_priors"]["fk"]
        gripped = k8 @ transform(
            fk["tcp_to_block_xyz"], Rotation.from_euler("xyz", fk["tcp_to_block_rpy"]).as_matrix())
        priors = [self.prior(prior, *REQUEST[mode]),
                  self.prior(gripped, "seed+fk", fk["weight"])]
        d = points - origin
        r = np.linalg.norm(d, axis=1)
        k = r > 1e-9
        context = self.core.SensorContext.from_arrays(
            a(origin), a(d[k] / r[k, None]), a(r[k]), np.zeros((0, 3)))
        split = self.node["touching_row_split"]
        return self.core.detect_request(
            a(cut), self.params, context, priors, refine_enabled=True,
            elevated_cluster_max_center_z=self.node["detector"]["elevated_prior_cluster_max_center_z"],
            touching_row_split=split["enabled"], seam_gap_m=split["seam_gap_m"],
            extent_tolerance_m=split["extent_tolerance_m"], request_prior_count=1)

    @staticmethod
    def prior(pose, source, weight):
        return dict(position=tuple(pose[:3, 3]), source=source, weight=weight,
                    quat_xyzw=tuple(Rotation.from_matrix(pose[:3, :3]).as_quat()),
                    translation_tolerance_m=MATCH[0], orientation_tolerance_rad=MATCH[1])

    @staticmethod
    def choose(found, prior):
        """Index of the answer the world model takes: nearest inside the prior's window."""
        yaw, best = np.arctan2(prior[1, 0], prior[0, 0]), (np.inf, None)
        for i, (p, d) in enumerate(zip(found["poses"], found["diagnostics"])):
            off = np.linalg.norm(np.array(p["position"]) - prior[:3, 3])
            r = np.array(p["rotation"])
            turn = abs(np.arctan2(r[1, 0], r[0, 0]) - yaw) % np.pi
            if (off <= MATCH[0] and min(turn, np.pi - turn) <= MATCH[1] and off < best[0]
                    and max(p["confidence"], d["evidence"]["score"]) >= MATCH[2]):
                best = (off, i)
        return best[1]
