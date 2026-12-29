"""
Changes to the crane itself (--change; off: as before), each with the errors its hardware keeps.

slew-fine: a small valve without dead zone beside the slew's main valve, for |u| <= range; the main one as before
    above. Inlet v = lag(u - pressure feedback) + zero offset through the spool's hysteresis, outlet opened alike
    (same back-pressure as the main valve's smallest step); command exactly 0: a seat valve holds the oil.
seat: pads centre the block in the jaws; where it is follows from the tool, no reading in the jaws. Tool by the joints
    (as reported), or with
tracker: by a total station on the site. A block's place, for the next one's target, is the last one before the jaws open.
near-lidar FILE (--near-lidar): a second lidar on the telescope head or the gripper: block in the jaws and first block of
    the wall in one scan, its place set against that one's; first blocks as before. Read again at the end of the entry.
pads: the jaws' centring pads of `seat` alone: block centred with their play, read as before.
long-read, with tracker: pads centre across the jaws' axis only (on the long sides); along the block it sits as gripped,
    known from one reading of the column's lidar, the first in the air.
one-scan: today's lidar finds the block in the jaws and the first block in the same scan, at every reading; their difference is
    set on the first block's place as read after its release (software). First blocks as before.
reread: today's lidar reads the block once more at the end of the entry, the miss is taken out (software).
two-reads: every reading in the air is the mean of two; a miss up to 3 cm still passes after the last pass (software).
mpc-transfer: the deployed MPC drives the loaded transfer and its settle wait (mpc.py; software).
hang-drive: small cylinders across the two hanging links push the block onto its slot, from just before the stroke
    to load-off, by the place the tree has (joints x last reading, or the above); friction of their seals always.
"""

import numpy as np
from actuation import stream

GRIP_Z = 1.05  # = world.GRIP_Z

NAMES = ("slew-fine", "seat", "tracker", "near-lidar", "hang-drive", "pads", "long-read", "one-scan", "reread", "two-reads", "mpc-transfer")
VALUES = {  # nominal; --change-set NAME=V
    # slew-fine, Rexroth 4WRPEH 6 (RE 29035), 4 l/min: hysteresis 0.2 %, zero 1 % ex works + 1 % per 40 K, 10 ms
    "range": 0.03,  # rad/s = 2.3 l/min
    "zero": 0.5e-3,  # rad/s, sd over walls
    "hysteresis": 0.1e-3,  # rad/s, full width
    "gain_error": 0.05,  # sd over walls, map refitted
    "lag_s": 0.02,
    "p": 0.5, "i": 0.05, "damp": 2e-6,  # seeds 10 to 14; 1/s, 1/s^2, rad/s per N m of the pressure torque's fast part
    "wash_s": 3.0,  # s, slow part taken out of the pressure feedback
    # seat, per grasp
    "seat": 2.0e-3,  # m, sd per axis
    "seat_yaw": 3.0e-3,  # rad, sd
    "joints": 5.0e-3,  # m, sd per axis and placement: give no joint sees, on top of the model's own
    # tracker, Trimble ATS: 2 mm, 83 ms; station's place on the site; prism against the tool
    "station": 2.0e-3,  # m, sd per axis and wall
    "prism": 2.0e-3,  # m, sd per axis and placement
    "noise": 2.0e-3,  # m, sd per sample
    "latency_s": 0.083,
    # near-lidar
    "mount": 3.0e-3,  # m, sd per axis and wall: calibration to the head (gripper)
    "turn": 2.0e-3,  # rad, sd per axis and wall, the same
    "sway": 2.0e-3,  # rad, sd per axis and scan: attitude of the head as reported
    "scale": 0.0,  # share of the Seyond's angle scale left in (perception.ANGLE_SCALE)
    "prior": 15.0e-3,  # m, sd per axis: where the detector looks for the block in the jaws
    "jump": 0.03,  # m, a reading further from the last one in the tool's frame is read again
    # mpc-transfer
    "wire_s": 0.06,  # s, measurement to JTC, wire_chain --latency of issue 304
    "sway_noise": 1.0,  # x noise and zero of tip and tilt (mpc.Sway)
    # hang-drive
    "reach": 0.06,  # m at the block
    "speed": 0.02,  # m/s at the block
    "seals": 60.0,  # N m, friction per link
    "angle": 1.0e-3,  # rad, sd per placement of the hang's reading
    "ratio": 0.5,  # damping while it acts, of critical
}


def add_arguments(parser):
    parser.add_argument("--change", nargs="+", default=[], choices=NAMES, help=__doc__.split("\n\n")[1])
    parser.add_argument("--near-lidar", metavar="JSON", help="--change near-lidar: where it sits (changes.NearLidar)")
    parser.add_argument("--change-set", nargs="+", default=[], metavar="NAME=V", help="value of a change (changes.VALUES)")


def values(options):
    given = dict(x.split("=") for x in getattr(options, "change_set", None) or [])
    if unknown := set(given) - set(VALUES):
        raise SystemExit(f"--change-set: {sorted(unknown)}")
    return {**VALUES, **{k: float(v) for k, v in given.items()}}


class FineValve:
    """slew-fine, inside actuation.SlewOne."""

    def __init__(self, options, dt, back):
        """back: outlet conductance over inlet flow, 1/(N m), of the main valve's smallest step."""
        self.v, self.dt, self.back = values(options), dt, back
        rng = stream(options.seed, f"fine {getattr(options, 'plan', '')}")
        self.zero, self.gain = self.v["zero"] * rng.standard_normal(), 1.0 + self.v["gain_error"] * rng.standard_normal()
        self.reset()

    def reset(self):
        self.spool = self.flow = self.slow = 0.0
        self.shut = True

    def main(self, u):
        """What is left for the main valve."""
        return u if abs(u) > self.v["range"] else 0.0

    def step(self, u, torque):
        """Inlet flow with its sign, rad/s; 0.0: seat valve shut."""
        v = self.v
        if self.shut:
            self.slow = torque
        self.slow += self.dt / v["wash_s"] * (torque - self.slow)
        self.shut = u == 0.0
        if self.shut:
            self.spool = self.flow = 0.0
            return 0.0
        x = np.clip(u - v["damp"] * (torque - self.slow), -v["range"], v["range"])
        self.spool = min(max(self.spool, x - v["hysteresis"] / 2), x + v["hysteresis"] / 2)
        self.flow += (1.0 - np.exp(-self.dt / v["lag_s"])) * (self.gain * self.spool + self.zero - self.flow)
        return self.flow


class Place:
    """seat, tracker: where the block in the jaws is, without a reading of it."""

    def __init__(self, options, world):
        self.w, self.v, self.tracked = world, values(options), "tracker" in options.change
        self.rng = stream(options.seed, f"seat {options.plan}")
        self.station = self.v["station"] * self.rng.standard_normal(3)
        self.lag = int(round(self.v["latency_s"] / 0.01))
        self.long, self.along = "long-read" in options.change, 0.0  # reading error along the block, m; None: not read yet

    def read(self, m):
        """long-read: the column's reading (x, y, ..) of the block in the jaws sets its place along itself."""
        x, y, _, yaw = self.w.block_pose(self.w.carried)
        self.along = float((m[:2] - (x, y)) @ (np.cos(yaw), np.sin(yaw)))

    def grasp(self, shift=(0.0, 0.0)):
        """(x, y) and turn of a new block in the jaws; its errors, drawn per grasp."""
        r, v = self.rng, self.v
        seat, turn = v["seat"] * r.standard_normal(2), v["seat_yaw"] * r.standard_normal()
        own = r.standard_normal(3) * (v["prism"] if self.tracked else v["joints"])
        self.error, self.turn = np.r_[seat, 0.0] + own, turn
        if self.long:
            seat, self.along, self.error = np.array([shift[0], seat[1]]), None, own
            self.across = float(self.v["seat"] * r.standard_normal())
        return seat, turn

    def attached(self):
        """The block in the tool's frame as the drawing has it, once the crane holds it."""
        w = self.w
        R, Rm = w.data.xmat[w.tcp].reshape(3, 3), w.data.xmat[w.mount].reshape(3, 3)
        self.seat = R.T @ Rm @ (w.hand_pos - w.tcp_in_k8)
        self.yaw = w.block_pose(w.carried)[3] - np.arctan2(R[1, 0], R[0, 0]) + self.turn

    def block(self):
        """(x, y, z, yaw), K0."""
        w = self.w
        p, R = w.fk_tcp()
        yaw = self.yaw + np.arctan2(R[1, 0], R[0, 0])
        if self.tracked:
            p = w.log[max(-len(w.log), -1 - self.lag)][13:16] + self.station + self.v["noise"] * self.rng.standard_normal(3)
            if self.long:
                c, s = np.cos(yaw), np.sin(yaw)
                p = p + (self.along or 0.0) * np.array([c, s, 0.0]) + self.across * np.array([-s, c, 0.0])
            return np.r_[p + self.error, yaw]
        return np.r_[(p + R @ self.seat + self.error)[:2], p[2] - GRIP_Z, yaw]  # height as the tree has it


class NearLidar:
    """near-lidar: json {body: head | jaw, sensors: [4x4 body -> sensor], settings: detector's}."""

    def __init__(self, options, world):
        import json

        import perception
        from detector import Detector

        self.w, self.v, self.rng = world, values(options), stream(options.seed, f"near {options.plan}")
        with open(options.near_lidar) as f:
            p = json.load(f)
        self.body, self.sensors = p["body"], [np.array(x) for x in p["sensors"]]
        self.lidar = perception.Perception(dict(angle_scale=self.v["scale"]), self.rng)
        self.lidar.detector = Detector(options.detector, None, p["settings"])
        self.wrong = [self.error(self.v["mount"], self.v["turn"]) for _ in self.sensors]
        self.last, self.count = None, dict(read=0, jump=0, lost=0)
        self.log = []  # per scan: t, read less true of the difference (x, y, z, yaw), taken

    def error(self, shift, turn):
        from scipy.spatial.transform import Rotation

        t = np.eye(4)
        t[:3, 3], t[:3, :3] = self.rng.normal(0, shift, 3), Rotation.from_rotvec(self.rng.normal(0, turn, 3)).as_matrix()
        return t

    def frame(self):
        """Head (at the tip pivot) or tool as they stand, 4x4."""
        import perception

        w, t = self.w, np.eye(4)
        if self.body == "head":
            t[:3, :3] = perception._fk(w.plant.q, "TIP")[:3, :3]
            t[:3, 3] = w.data.xanchor[w.model.dof_jntid[w.plant._dof[4]]] + w.offset
        else:
            R = w.data.xmat[w.tcp].reshape(3, 3)
            t[:3, :3], t[:3, 3] = np.c_[np.cross(R[:, 1], -R[:, 2]), R[:, 1], -R[:, 2]], w.data.xpos[w.tcp] + w.offset
        return t

    def scan(self, ref):
        """Block in the jaws less block `ref`, (x, y, z, yaw), by the sensor that sees more of both; None: not found."""
        from detector import level, surface_distance

        w, blocks, out = self.w, self.w.blocks, (0, None)
        body = self.frame()
        rails = [np.eye(4) for _ in range(4)]
        for t, n in zip(rails, ("K9", "K10_left_rail", "K11", "K12_right_rail")):
            b = w.data.body(n)
            t[:3, :3], t[:3, 3] = b.xmat.reshape(3, 3), b.xpos + w.offset
        k8 = np.eye(4)
        k8[:3, :3], k8[:3, 3] = w.data.xmat[w.tcp].reshape(3, 3), w.data.xpos[w.tcp] + w.offset
        sway = self.error(0.0, self.v["sway"])
        for sensor, wrong in zip(self.sensors, self.wrong):
            true, seen, found = body @ sensor, body @ sway @ wrong @ sensor, []
            for b, mode in ((w.carried, "GRASPED"), (ref[0], "PLACED")):
                at = w.block_pose(b) + np.r_[self.v["prior"] * self.rng.standard_normal(3), 0.01 * self.rng.standard_normal()] if mode == "GRASPED" else ref[1]
                p = self.lidar._returns(w, {i: (x["pose"], x["size"]) for i, x in blocks.items()}, b, true, mode)
                p = self.scaled(p) @ seen[:3, :3].T + seen[:3, 3]
                near = (np.abs(surface_distance((p - w.block_pose(b)[:3]) @ level(w.block_pose(b))[:3, :3])) < 0.05).sum()
                pose = self.lidar.detector(p, seen[:3, 3], dict(prior=level(at), mode=mode, k8=k8, rails=[(rails[0], rails[1]), (rails[2], rails[3])]))
                found.append((near, pose))
            if all(x is not None for _, x in found) and min(n for n, _ in found) > out[0]:
                out = min(n for n, _ in found), found[0][1] - found[1][1], found[0][1], (seen @ np.linalg.inv(true)) @ k8
        if out[1] is None:
            return None
        in_tool = out[3][:3, :3].T @ (out[2][:3] - out[3][:3, 3])
        return out[1], in_tool

    def scaled(self, p):
        import perception

        return perception._angle_scale(p, self.v["scale"]) if self.v["scale"] else p

    def read(self, ref):
        """Block in the jaws in K0 as told by the first block's refined pose; None: use the column's lidar."""
        self.count["read"] += 1
        for _ in range(3):
            found = self.scan(ref)
            if found is None:
                self.count["lost"] += 1
                continue
            d, tool = found
            miss = d - (self.w.block_pose(self.w.carried) - self.w.block_pose(ref[0]))
            miss[3] = (miss[3] + np.pi / 2) % np.pi - np.pi / 2
            self.log.append([self.w.t, *miss, 0.0])
            jump = self.last is None or np.linalg.norm((tool - self.last)[:2]) > self.v["jump"]
            self.last = tool
            if jump:  # two alike in a row are believed, the first one too
                self.count["jump"] += 1
                continue
            self.log[-1][-1] = 1.0
            m = ref[1] + d
            m[3] = ref[1][3] + (d[3] + np.pi / 2) % np.pi - np.pi / 2
            return m
        return None


class HangDrive:
    """hang-drive: torque on tip and tilt that holds the block `shift` (m, K0 xy) off its plumb place."""

    def __init__(self, options, world):
        self.w, self.v, m = world, values(options), world.model
        self.dof = world.plant._dof[[4, 5]]
        m.dof_frictionloss[self.dof] += self.v["seals"]
        self.rng = stream(options.seed, f"hang {options.plan}")
        self.jac, self.none = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.goal, self.fading, self.shift, self.miss = None, 0.0, np.zeros(2), np.inf

    def on(self, goal, where):
        """goal: xy, K0; where(): the block's xy as the tree has it."""
        w = self.w
        w.mj.mj_jacBody(w.model, w.data, self.jac, self.none, w.hand)
        self.J = self.jac[:2, self.dof].copy()  # block over (tip, tilt), m/rad
        pivot = w.data.xanchor[w.model.dof_jntid[self.dof[0]]]
        tool = w.model.body_subtreemass[w.model.body("moved_with_q6").id]
        com = w.data.subtree_com[w.model.body("moved_with_q6").id]
        deep = pivot[2] - w.data.xpos[w.hand][2]
        self.k = 9.81 * tool * (pivot[2] - com[2]) / deep**2  # N/m at the block
        self.c = 2.0 * self.v["ratio"] * np.sqrt(self.k * tool)
        bias = self.v["angle"] * deep * self.rng.standard_normal(2)
        self.goal, self.where, self.fading = np.asarray(goal, float), lambda: where()[:2] + bias, 0.0
        self.shift, self.miss, self.lean = np.zeros(2), np.inf, None
        self.scale = deep / (pivot[2] - com[2])

    def off(self, span=1.0):
        """Cylinders to float within `span` s."""
        if self.goal is not None:
            self.goal, self.fading, self.from_ = None, span, (self.w.t, self.shift.copy())

    def update(self, h):
        if self.goal is None and self.fading == 0.0:
            return
        if self.goal is None:
            left = 1.0 - (self.w.t - self.from_[0]) / self.fading
            self.shift = max(left, 0.0) * self.from_[1]
            if left <= 0.0:
                self.fading, self.lean = 0.0, None
                self.torque(np.zeros(2))
                return
        else:
            e = self.goal - self.where()
            self.miss = float(np.hypot(*e))
            step = e * h / max(1.0, self.miss / self.v["speed"])  # 1/s
            x = self.shift + step
            self.shift = x * min(1.0, self.v["reach"] / max(np.hypot(*x), 1e-9))
        d, m = self.w.data, self.w.model  # rate against plumb: tool's IMU
        lean = self.scale * (d.subtree_com[m.body("moved_with_q6").id] - d.xanchor[m.dof_jntid[self.dof[0]]])[:2]
        rate = np.zeros(2) if self.lean is None else (lean - self.lean) / h
        self.lean = lean
        self.torque(self.J.T @ (self.k * self.shift - self.c * rate))

    def torque(self, tau):
        """Each cylinder turns its link and holds against the one above (the plant clears qfrc_applied)."""
        m, d = self.w.model, self.w.data
        body = m.dof_bodyid[self.dof]
        d.xfrc_applied[np.r_[body, m.body_parentid[body]], 3:] = 0.0
        for t, dof, b in zip(tau, self.dof, body):
            couple = t * d.xaxis[m.dof_jntid[dof]]
            d.xfrc_applied[b, 3:] += couple
            d.xfrc_applied[m.body_parentid[b], 3:] -= couple
