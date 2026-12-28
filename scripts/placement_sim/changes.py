"""
Changes to the crane itself (--change; off: as before), each with the errors its hardware keeps.

slew-fine: a small valve without dead zone beside the slew's main valve, for |u| <= range; the main one as before
    above. Inlet v = lag(u - pressure feedback) + zero offset through the spool's hysteresis, outlet opened alike
    (same back-pressure as the main valve's smallest step); command exactly 0: a seat valve holds the oil.
seat: pads centre the block in the jaws; where it is follows from the tool, no reading in the jaws. Tool by the joints
    (as reported), or with
tracker: by a total station on the site. A block's place, for the next one's target, is the last one before the jaws open.
hang-drive: small cylinders across the two hanging links push the block onto its slot, from just before the stroke
    to load-off, by the place the tree has (joints x last reading, or the above); friction of their seals always.
"""

import numpy as np
from actuation import stream

GRIP_Z = 1.05  # = world.GRIP_Z

NAMES = ("slew-fine", "seat", "tracker", "hang-drive")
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
    # hang-drive
    "reach": 0.06,  # m at the block
    "speed": 0.02,  # m/s at the block
    "seals": 60.0,  # N m, friction per link
    "angle": 1.0e-3,  # rad, sd per placement of the hang's reading
    "ratio": 0.5,  # damping while it acts, of critical
}


def add_arguments(parser):
    parser.add_argument("--change", nargs="+", default=[], choices=NAMES, help=__doc__.split("\n\n")[1])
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

    def grasp(self):
        """(x, y) and turn of a new block in the jaws; its errors, drawn per grasp."""
        r, v = self.rng, self.v
        seat, turn = v["seat"] * r.standard_normal(2), v["seat_yaw"] * r.standard_normal()
        own = r.standard_normal(3) * (v["prism"] if self.tracked else v["joints"])
        self.error, self.turn = np.r_[seat, 0.0] + own, turn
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
            return np.r_[p + self.error, yaw]
        return np.r_[(p + R @ self.seat + self.error)[:2], p[2] - GRIP_Z, yaw]  # height as the tree has it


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
