"""
Crane, blocks and the JTC tick of the placement sim (issue 363 step 1).

The tuned plant is `replay.build` (MuJoCo + C3, `actuation`, `passive`); this adds the blocks
as contact bodies and drives the plant through the JTC as `wire_chain --jtc-only` does.
Everything here is K0_mounting_base. The grasped block is a massless geometry body under the
rotator plus `carry_payload`'s 880 kg (the replay's tuned com); at release it is swapped for a
free body at the same pose and velocity.
"""

import contextlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wire_chain"))

import actuation  # noqa: E402
import crane_model.mujoco_plant as mujoco_plant  # noqa: E402
import harness  # noqa: E402
import passive  # noqa: E402
import replay  # noqa: E402
import springs  # noqa: E402
from crane_model.actuator import C3Actuator  # noqa: E402
from crane_model.conventions import canonical_joints  # noqa: E402
from crane_model.mujoco_plant import TOOL_INDEX  # noqa: E402
from crane_model.symbolic import PAYLOAD_MOUNT_LINK  # noqa: E402
from crane_model.viewing import TCP_BODY  # noqa: E402
from crane_mpc.horizon import _jtc_cubic  # noqa: E402
from feedback import Feedback  # noqa: E402
from harness import PASSIVE, PLANNED  # noqa: E402
from wire_chain import carry_payload  # noqa: E402

SIZE = np.array([0.9, 0.6, 0.6])  # m, long axis = block x
MASS = 880.0  # kg
MU = 0.6  # block friction, Gazebo since issue 345
SOLREF = (0.004, 1.0)  # contact time constant s, >= 2 timesteps
LOAD_TAU = 0.3  # s, carried-load filter on the contact force
GRIP_Z = 1.05  # m, block centre under K8 TCP: block_grip_z_offset + tcp_z_offset
STUD_X, STUD_Y = (-0.3, 0.0, 0.3), (-0.15, 0.15)
STUD = (0.065, 0.025, 0.05)  # half base, half top, height m; wiki concrete_block
RECESS = (0.075, 0.06)  # half opening, depth m
K0_IN_WORLD = np.array([-6.939, 0.350, 1.141])  # world_model.yaml; K0 = truck yawed pi
BOOM = "theta2_boom_joint"
JAWS = (TCP_BODY, "K10_left_rail", "K12_right_rail")  # PZS100 frame and rails, pzs100_description
RAILS = ("K9", "K10_left_rail", "K11", "K12_right_rail")  # jaw arm, rail; left, right
NAMES = canonical_joints()


def to_k0(p):
    """World (plan) xy or xyz -> K0; a yaw gains pi."""
    p = np.asarray(p, float)
    return np.r_[K0_IN_WORLD[:2] - p[:2], p[2:] - K0_IN_WORLD[2]]


def to_world(p):
    p = np.asarray(p, float)
    return np.r_[K0_IN_WORLD[:2] - p[:2], p[2:] + K0_IN_WORLD[2]]


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def yaw_of_R(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def block_parts(studs, recess):
    """(kind, half size or None, pos) in the block frame, centre of the 0.9 x 0.6 x 0.6 envelope.

    Recesses only where a block sits on studs: a flat underside on the ground is a fifth of
    the contacts.
    """
    hx, hy, hz = SIZE / 2
    studs_on_top = (
        [("stud", None, (x, y, hz)) for x in STUD_X for y in STUD_Y] if studs else []
    )
    if not (studs and recess):
        return [("box", (hx, hy, hz), (0, 0, 0))] + studs_on_top
    r, d = RECESS
    parts = [("box", (hx, hy, hz - d / 2), (0, 0, d / 2))]
    slab_z = -hz + d / 2
    ys = sorted({-hy, hy} | {y + s * r for y in STUD_Y for s in (-1, 1)})
    gaps_y = [(a, b) for a, b in zip(ys[:-1], ys[1:])]
    xs = sorted({-hx, hx} | {x + s * r for x in STUD_X for s in (-1, 1)})
    gaps_x = [(a, b) for a, b in zip(xs[:-1], xs[1:])]
    for k, (y0, y1) in enumerate(gaps_y):
        recess_band = k % 2 == 1  # bands holding the recesses
        for j, (x0, x1) in enumerate(gaps_x if recess_band else [(-hx, hx)]):
            if recess_band and j % 2 == 1:
                continue  # the recess itself
            parts.append(
                (
                    "box",
                    ((x1 - x0) / 2, (y1 - y0) / 2, d / 2),
                    ((x0 + x1) / 2, (y0 + y1) / 2, slab_z),
                )
            )
    return parts + studs_on_top


def _add_block(mujoco, body, prefix, studs, recess, massless):
    for k, (kind, half, pos) in enumerate(block_parts(studs, recess)):
        geom = body.add_geom(
            name=f"{prefix}_{k}",
            pos=list(pos),
            friction=[MU, 0.005, 1e-4],
            solref=list(SOLREF),
        )
        if kind == "box":
            geom.type, geom.size = mujoco.mjtGeom.mjGEOM_BOX, list(half)
        else:
            geom.type, geom.meshname = mujoco.mjtGeom.mjGEOM_MESH, "stud"
        if massless:
            geom.density = 0.0
        elif k == 0:
            geom.mass = MASS
        else:
            geom.density = 0.0


def _scenery(recessed, studs, sprung=False):
    def build(mujoco, xml):
        scene = mujoco.MjSpec.from_string(mujoco_plant._SCENE_XML)
        crane = mujoco.MjSpec.from_string(xml)
        if sprung:  # on the crane's spec: its compiler reads radians, the scene's degrees
            springs.add(crane, mujoco)
        scene.attach(crane, frame=scene.worldbody.add_frame(), prefix="")
        if studs:
            b, t, h = STUD
            vert = [(sx * b, sy * b, 0) for sx in (-1, 1) for sy in (-1, 1)]
            vert += [(sx * t, sy * t, h) for sx in (-1, 1) for sy in (-1, 1)]
            scene.add_mesh(name="stud", uservert=np.ravel(vert).tolist())
        hand = scene.body(PAYLOAD_MOUNT_LINK).add_body(
            name="hand_block", quat=[0, 1, 0, 0]
        )
        for recess in (False, True):
            _add_block(mujoco, hand, f"hand{int(recess)}", studs, recess, massless=True)
        for i, recess in enumerate(recessed):
            body = scene.worldbody.add_body(
                name=f"block{i}", pos=[-40.0 - 3 * i, 20.0, 0.0]
            )
            body.add_freejoint()
            _add_block(mujoco, body, f"block{i}", studs, recess, massless=False)
        return scene.compile()

    return build


class Track:
    """One trajectory as the JTC samples it: cubic pos/vel between points, effort linear."""

    def __init__(self, t0, times, q, dq, effort=None, q_now=None, dq_now=None):
        self.t = t0 + np.asarray(times, float)
        self.q, self.dq = np.asarray(q, float), np.asarray(dq, float)
        self.eff = (
            np.zeros_like(self.q) if effort is None else np.asarray(effort, float)
        )
        self.before = None if q_now is None else (t0, q_now, dq_now)

    @classmethod
    def hold(cls, t0, q):
        return cls(t0, [0.0], [q], [np.zeros_like(q)])

    @property
    def end(self):
        return float(self.t[-1])

    def sample(self, t):
        if t >= self.t[-1]:
            return self.q[-1], self.dq[-1] * 0.0, self.eff[-1]
        if t < self.t[0]:
            if self.before is None:
                return self.q[0], self.dq[0], self.eff[0]
            (t0, p0, v0), i = self.before, 0
            e0 = np.zeros_like(p0)
            t1 = self.t[0]
        else:
            i = np.searchsorted(self.t, t, side="right") - 1
            t0, p0, v0, e0 = self.t[i], self.q[i], self.dq[i], self.eff[i]
            i, t1 = i + 1, self.t[i + 1]
        q, dq = _jtc_cubic(t0, t1, p0, v0, self.q[i], self.dq[i], t)
        return q, dq, e0 + (self.eff[i] - e0) * (t - t0) / (t1 - t0)


class BoomPlay:
    """--boom-play: the encoder stands (--statics: follows `share` of the boom) until the boom has crossed the width; angle and speed errors as the hardware's filter passes them."""

    def __init__(self, width, share=0.0, lifted=None):
        """lifted: boom less encoder after a lift, rad; default the high end."""
        self.width, self.share = width, share
        self.lifted = width if lifted is None else lifted
        self.start(0.0)

    def start(self, boom):
        """Boom angle after a lift, rad."""
        self.hidden = self.lifted
        self.encoder, self.boom = boom - self.hidden, boom
        self.x, self.dq, self.dv = np.array([self.hidden, 0.0]), self.hidden, 0.0

    def update(self, boom):
        """One 10 ms tick: dq, dv = true less reported angle, speed."""
        self.encoder += self.share * (boom - self.boom)
        self.encoder, self.boom = min(max(self.encoder, boom - self.width), boom), boom
        self.hidden = boom - self.encoder
        a, b = self.x  # crane_hardware.ros2_control.yaml kalman_filter, on the difference (gyro and encoder differ by hidden)
        inn = self.hidden - a
        self.dq, bias = a + 0.055243 * inn, b - 0.156957 * inn
        self.dv = -bias
        self.x = np.array([a + 0.056813 * inn - 0.01 * b, bias])


class BoomImu:
    """--lever boom-imu: error of the boom's pitch by the link IMUs, rad: slow wander + noise. 18 Nov: height of the
    block from the last reading to contact 5.2 mm RMS at 6 m (joint/out/leave.txt), step to step at rest 0.07 mrad."""

    WANDER, TAU, NOISE = 0.6e-3, 30.0, 0.07e-3  # rad (0.85e-3 between two times), s, rad

    def __init__(self, rng):
        self.rng, self.slow = rng, 0.0
        self.error = 0.0

    def update(self, h):
        a = np.exp(-h / self.TAU)
        self.slow = a * self.slow + self.WANDER * np.sqrt(1 - a * a) * self.rng.standard_normal()
        self.error = self.slow + self.NOISE * self.rng.standard_normal()


class World:
    """Plant + JTC + blocks; one `tick` = one 10 ms JTC cycle."""

    def __init__(self, options, block_ids, recessed, perception, elastic, rng):
        """`recessed`: per block, whether it sits on studs (upper course)."""
        self.options, self.rng = options, rng
        self.perception, self.elastic = perception, elastic
        self.ids, self.recessed = list(block_ids), list(recessed)
        original = mujoco_plant.with_scenery
        sprung = getattr(options, "elastic_joints", False)
        mujoco_plant.with_scenery = _scenery(self.recessed, options.studs, sprung)
        try:
            self.plant, self.fit, _ = replay.build(options, 0.0)
        finally:
            mujoco_plant.with_scenery = original
        p, mj, m = self.plant, self.plant._mj, self.plant.model
        self.mj, self.model, self.data = mj, m, p.data
        tilt = getattr(options, "truck_pitch", 0.0), getattr(options, "truck_roll", 0.0)
        if any(tilt):  # static truck tilt: the ground stays K0's xy plane
            m.opt.gravity[:] = passive.gravity(*tilt, np.linalg.norm(m.opt.gravity))
        self.springs = springs.Springs(p) if sprung else None
        play = getattr(options, "boom_play", None)
        self.play = BoomPlay(play) if play else None
        if st := getattr(options, "statics", None):
            self.play = BoomPlay(st["boom_play_rad"], st["boom_play_share"], st["boom_play_start_rad"])
        noise, smooth = getattr(options, "feedback_noise", None), getattr(options, "feedback_smooth", False)
        self.sensed = None
        if noise is not None or smooth:
            self.sensed = Feedback(noise, actuation.stream(options.seed, f"feedback {options.plan}"), smooth)
        levers = getattr(options, "lever", None) or ()
        self.true_boom = "boom-true" in levers or "boom-imu" in levers
        self.imu = BoomImu(actuation.stream(options.seed, f"imu {options.plan}")) if "boom-imu" in levers else None
        self.slew_shut = False  # --lever slew-shut, during the stroke
        self.rail = None  # --lever slew-ideal while it acts: slew angle the column is held at
        change, self.place_of, self.drive, self.near, self.pads = getattr(options, "change", None) or (), None, None, None, None
        self.slew_gains = self.mpc = None
        given = getattr(options, "change_set", None) or []
        if change or given:
            import changes

            self.place_of = changes.Place(options, self) if {"seat", "tracker"} & set(change) else None
            self.pads = self.place_of or (changes.Place(options, self) if "pads" in change else None)
            self.drive = changes.HangDrive(options, self) if "hang-drive" in change else None
            self.near = changes.NearLidar(options, self) if "near-lidar" in change else None
            if "slew-fine" in change or any(x.startswith("p=") for x in given):  # p, i alone: today's valve
                self.slew_gains = changes.values(options)
        name = lambda kind, n: mj.mj_name2id(m, kind, n)  # noqa: E731
        self.mount = name(mj.mjtObj.mjOBJ_BODY, PAYLOAD_MOUNT_LINK)
        self.tcp = name(mj.mjtObj.mjOBJ_BODY, TCP_BODY)
        self.hand = name(mj.mjtObj.mjOBJ_BODY, "hand_block")
        self.boom = name(mj.mjtObj.mjOBJ_JOINT, BOOM)
        self.bodies = [
            name(mj.mjtObj.mjOBJ_BODY, f"block{i}") for i in range(len(self.ids))
        ]
        self.free = [m.jnt_qposadr[m.body_jntadr[b]] for b in self.bodies]
        self.free_v = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.bodies]
        geoms = lambda body: np.flatnonzero(m.geom_bodyid == body)  # noqa: E731
        named = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
        self.hand_sets = [
            [g for g in geoms(self.hand) if named(g).startswith(f"hand{r}_")]
            for r in (0, 1)
        ]
        self.hand_geoms = self.hand_sets[0]
        self.jaw_geoms = [g for b in JAWS for g in geoms(name(mj.mjtObj.mjOBJ_BODY, b))
                          if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1]
        self.occluder = None
        on = np.r_[
            [name(mj.mjtObj.mjOBJ_GEOM, "ground")], *[geoms(b) for b in self.bodies]
        ]
        m.geom_contype[on] = m.geom_conaffinity[on] = 1
        bodies = np.unique(m.geom_bodyid[np.r_[on, self.hand_geoms]].astype(int))
        m.body_contype[bodies] = m.body_conaffinity[bodies] = (
            1  # broadphase filters by body
        )
        m.geom_friction[on[0]] = (MU, 0.005, 1e-4)
        if (mu := getattr(options, "stud_friction", None)) is not None:
            studs = [g for g in np.r_[on, self.hand_geoms, *self.hand_sets] if m.geom_type[int(g)] == mj.mjtGeom.mjGEOM_MESH]
            m.geom_friction[np.unique(studs).astype(int), 0] = mu
        m.geom_solref[on[0]] = SOLREF
        self.mount_inertial = (
            m.body_mass[self.mount],
            m.body_ipos[self.mount].copy(),
            m.body_iquat[self.mount].copy(),
            m.body_inertia[self.mount].copy(),
        )
        p.set_state(np.zeros(8))
        Rm = p.data.xmat[self.mount].reshape(3, 3)
        tcp_local = Rm.T @ (p.data.xpos[self.tcp] - p.data.xpos[self.mount])
        self.tcp_in_k8 = tcp_local
        hang = getattr(elastic, "IN_AIR_HANG", GRIP_Z)
        self.hand_pos = tcp_local + np.array([0.0, 0.0, hang])  # K8 z hangs down
        m.body_pos[self.hand] = self.hand_pos
        for k in range(len(self.ids)):
            self.data.qpos[self.free[k] + 2] = (
                mujoco_plant.GROUND_Z + SIZE[2] / 2 + 0.001
            )
        self.carried, self.where = None, {i: "parked" for i in self.ids}
        self.t, self.track, self.chain, self.log = 0.0, None, None, []
        self.jtc_on = True  # trajectory_controller_a2b active; off: no command reaches Psi
        self.fade = None  # --release-ramp: (t0, s, F, M) of the released block's hold on the mount
        self.payload, self.offset, self.watch = 0.0, np.zeros(3), None
        self.load = 0.0  # kg carried: payload less the contact support
        self.tip_offset, self.d_p, self.d_R, self.slew_direction = (
            0.0,
            np.zeros(3),
            np.eye(3),
            0,
        )

    # --- blocks ------------------------------------------------------------

    def block_pose(self, block_id):
        """Return the true (x, y, z, yaw) in K0 of a block, carried or free."""
        body = (
            self.hand
            if block_id == self.carried
            else self.bodies[self.ids.index(block_id)]
        )
        R = self.data.xmat[body].reshape(3, 3)
        return np.r_[self.data.xpos[body], yaw_of_R(R)]

    def place_block(self, block_id, pose):
        """Put a free block at (x, y, z, yaw) K0, at rest."""
        k = self.ids.index(block_id)
        a, v = self.free[k], self.free_v[k]
        self.data.qpos[a : a + 3] = pose[:3]
        self.data.qpos[a + 3 : a + 7] = (np.cos(pose[3] / 2), 0, 0, np.sin(pose[3] / 2))
        self.data.qvel[v : v + 6] = 0.0
        self.where[block_id] = "placed"
        self.plant.forward()

    def attach(self, block_id, q, yaw_in_hand=0.0, shift=(0.0, 0.0), tilt=0.0, com=(0.0, 0.0), hang=None):
        """Crane to `q` (canonical eight), block hanging in the jaws, both at rest; com: --grasp-com, m;
        hang: block centre under the TCP, m (default: elastic's)."""
        m = self.model
        self.carried, self.where[block_id] = block_id, "hand"
        self.hand_pos = np.r_[shift, self.hand_pos[2] if hang is None else self.tcp_in_k8[2] + hang]
        m.body_pos[self.hand] = self.hand_pos
        self.offset = np.full(3, np.nan)  # written by _seed's _elastic, also when equal to the last grasp's
        c, s = np.cos(yaw_in_hand / 2), np.sin(yaw_in_hand / 2)
        ct, st = np.cos(tilt / 2), np.sin(tilt / 2)
        m.body_quat[self.hand] = (s * st, c * ct, -s * ct, c * st)  # Rx(pi), yaw, tilt about jaw y
        self.hand_geoms = self.hand_sets[self.recessed[self.ids.index(block_id)]]
        m.geom_contype[self.hand_geoms] = m.geom_conaffinity[self.hand_geoms] = 1
        with self._kept():  # mj_setConst rewrites qpos with qpos0
            carry_payload(
                self.plant,
                MASS,
                np.asarray(replay.PAYLOAD_COM, float) + np.r_[com, 0.0],
                replay.PAYLOAD_BOX,
            )
        self.payload = self.load = MASS
        self._seed(q)
        if getattr(self.options, "jaw_occlusion", False):
            quat = (0.0, c, -s, 0.0)
            self.occluder = self.perception.Occluder(self._jaws(quat))
            self.occluder.rails = self._in_hand([self.data.body(b).xpos for b in RAILS[1::2]], quat)

    def shift_in_jaws(self, d):
        """Move the carried block by d (K0 xy) in the jaws, as the mount stands now."""
        Rm = self.data.xmat[self.mount].reshape(3, 3)
        self.hand_pos = self.hand_pos + Rm.T @ np.r_[d, 0.0]
        self.model.body_pos[self.hand] = self.hand_pos + Rm.T @ self.offset
        self.plant.forward()

    def _jaws(self, quat):
        """The gripper's visual meshes (rails at the plant's q8) in the hand frame as gripped,
        hand at `quat` in the mount (no tilt: perception's box is level): they ride on the block,
        elastic offset and all."""
        m, d = self.model, self.data
        parts = []
        for g in self.jaw_geoms:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            f = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
            parts.append((self._in_hand(v, quat), f))
        return parts

    def _in_hand(self, points, quat):
        """World points in the hand frame as gripped, hand at `quat` in the mount."""
        Rm, Rh = self.data.xmat[self.mount].reshape(3, 3), np.empty(9)
        self.mj.mju_quat2Mat(Rh, np.asarray(quat, float))
        off = (np.asarray(points) - self.data.xpos[self.mount]) @ Rm - self.hand_pos
        return off @ Rh.reshape(3, 3)

    def tool_frames(self):
        """K8 TCP and both jaws' (arm, rail) frames of the crane's elastic/ tree, 4x4 in the ground frame:
        the reported joints with the telescope bent under its own weight (elastic.bending)."""
        q, d = self.q, self._scratch
        self.plant._write(d, q)
        bend = d.qpos[self.springs.qpos[2]]
        d.qpos[self.springs.qpos[2]] = bend + self.elastic.bending(dict(zip(NAMES, q)))
        self.mj.mj_kinematics(self.model, d)
        frames = []
        for body in (self.tcp, *(self.model.body(n).id for n in RAILS)):
            p, R, t = d.xpos[body].copy(), d.xmat[body].reshape(3, 3).copy(), np.eye(4)
            if getattr(self.options, "statics", None):
                o = self.to_truck(p, back=True)
                p, R = o, np.array([self.to_truck(p + a, back=True) - o for a in R.T]).T
            t[:3, :3], t[:3, 3] = R, p
            frames.append(t)
        d.qpos[self.springs.qpos[2]] = bend
        k8, a, b, c, e = frames
        return k8, [(a, b), (c, e)]

    def _hold(self):
        """Wrench the clamped block puts on the crane: hand contacts plus the payload's weight.

        World frame, force F and moment M about the world origin.
        """
        m, d, mj = self.model, self.data, self.mj
        hand, f6 = set(self.hand_geoms), np.zeros(6)
        F = m.body_mass[self.mount] * m.opt.gravity  # payload: the mount is massless when empty
        M = np.cross(d.xipos[self.mount], F)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in hand or c.geom2 in hand:
                mj.mj_contactForce(m, d, i, f6)
                R, sign = c.frame.reshape(3, 3).T, 1.0 if c.geom2 in hand else -1.0  # on geom2
                f = sign * R @ f6[:3]
                F, M = F + f, M + np.cross(c.pos, f) + sign * R @ f6[3:]
        return F, M

    def release(self, shift_across=0.0, shift=(0.0, 0.0), fade=None):
        """Jaws open: the carried block turns free, moved along the jaw axis and by `shift`.

        fade (s): the block's hold on the crane does not end at once but fades out linearly.
        """
        m, d, mj = self.model, self.data, self.mj
        if fade is not None:
            self.fade = (self.t, fade, *self._hold())
        block = self.carried
        k = self.ids.index(block)
        a, v = self.free[k], self.free_v[k]
        R = d.xmat[self.hand].reshape(3, 3)
        d.qpos[a : a + 3] = d.xpos[self.hand] + shift_across * R[:, 1]
        if np.any(shift):
            d.qpos[a : a + 2] += shift
        d.qpos[a + 3 : a + 7] = d.xquat[self.hand]
        vel = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.hand, vel, 0)
        d.qvel[v : v + 3], d.qvel[v + 3 : v + 6] = vel[3:], R.T @ vel[:3]
        m.geom_contype[self.hand_geoms] = m.geom_conaffinity[self.hand_geoms] = 0
        (
            m.body_mass[self.mount],
            m.body_ipos[self.mount],
            m.body_iquat[self.mount],
            m.body_inertia[self.mount],
        ) = self.mount_inertial
        with self._kept():
            mj.mj_setConst(m, d)
        self.carried, self.payload, self.load, self.where[block] = (
            None,
            0.0,
            0.0,
            "placed",
        )
        self.occluder = None

    @contextlib.contextmanager
    def _kept(self):
        state = self.data.qpos.copy(), self.data.qvel.copy()
        yield
        self.data.qpos[:], self.data.qvel[:] = state
        self.plant.forward()

    # --- crane -------------------------------------------------------------

    def _seed(self, q):
        """Plant at q (passive at its hang), JTC holding there, C3 holding the load up."""
        p = self.plant
        q = np.array(q, float)
        if self.play is not None:  # q is the encoder's
            q[1] += self.play.lifted
            self.play.start(q[1])
        for _ in range(1 if self.springs is None else 2):  # springs settled, then the hang
            if self.springs is not None:
                p.set_state(q)
                self.springs.settle()
            q[PASSIVE] = passive.hang(p, q)
        p.set_state(q)
        if self.springs is not None:
            self.springs.settle()
        self.chain = harness.Chain(
            p, q[TOOL_INDEX], actuation.chain_options(self.options), fit=self.fit
        )
        self.chain.actuator = actuation.wrap(
            self.chain.actuator, self.options, self.model.opt.timestep, plant=p
        )
        if getattr(self.options, "boom_i", None) is not None:
            self.chain.loop._i[1] = self.options.boom_i  # crane 16/18 Nov: 0.05, yaml 0.1
        if self.slew_gains is not None:
            self.chain.loop._p[0], self.chain.loop._i[0] = self.slew_gains["p"], self.slew_gains["i"]
        self.chain.actuator.reset(tau=p.h_eff)
        if self.sensed is not None:  # filter settled at the new pose
            self.sensed.start = True
            self._sense()
        self.track, self.jtc_on = Track.hold(self.t, self.feedback()[0]), True
        self._elastic()

    def _elastic(self):
        """
        Update the reported tip angle and the true block offset off the elastic module (10 Hz).

        Controller side: rigid FK of the reported q (q6 + tip_reading_offset when the module
        has one). Truth: FK(reported) + truth_offset(reported) - FK(plant), on the grasped block.
        At the carried load: the tip reads the boom un-bending as the block sets down (model F),
        while the block, bearing, stays where it stands.
        """
        off = self._offset(self.load)
        bearing = self.load < self.payload - 1.0
        if self.carried is not None and not bearing and np.any(off != self.offset):
            Rm = self.data.xmat[self.mount].reshape(3, 3)
            self.model.body_pos[self.hand] = self.hand_pos + Rm.T @ off
            self.offset = off

    def _offset(self, load):
        """Set the tip reading for `load` (kg) and return true TCP - plant TCP."""
        tip = getattr(self.elastic, "tip_reading_offset", None)
        self.d_p, self.d_R = np.zeros(3), np.eye(3)
        if self.springs is not None:
            return self._sprung_offset(tip)
        if tip is not None:
            self.tip_offset = tip(dict(zip(NAMES, self.plant.q)), load)
            p_rep, R_rep = self._fk(self.q)
            R = self.data.xmat[self.tcp].reshape(3, 3)
            self.d_p, self.d_R = p_rep - self.data.xpos[self.tcp], R_rep @ R.T
        return self.d_p + np.asarray(
            self.elastic.truth_offset(dict(zip(NAMES, self.q)), load), float
        )

    def _sprung_offset(self, tip):
        """Springs carry the payload; elastic's kinematic terms (gain, own bend, tip zero) stay."""
        q = dict(zip(NAMES, self.plant.q))
        self.tip_offset = tip(q, 0.0) if tip is not None else 0.0
        self._believe()
        structure = getattr(self.elastic, "_structure", None)
        if structure is None:
            return np.zeros(3)
        return self.springs.kinematic_offset(self.tcp, *structure(q, 0.0))

    def _believe(self):
        p_rep, R_rep = self._fk(self.q)  # controller: rigid FK of encoders and tip reading
        R = self.data.xmat[self.tcp].reshape(3, 3)
        self.d_p, self.d_R = p_rep - self.data.xpos[self.tcp], R_rep @ R.T

    def _fk(self, q):
        scratch = self._scratch = getattr(self, "_scratch", None) or self.mj.MjData(
            self.model
        )
        self.plant._write(scratch, q)
        self.mj.mj_kinematics(self.model, scratch)
        return scratch.xpos[self.tcp].copy(), scratch.xmat[self.tcp].reshape(
            3, 3
        ).copy()

    @property
    def q(self):
        """Joints as the controller reads them."""
        q = self.plant.q
        q[4] += self.tip_offset
        if self.play is not None:
            q[1] -= self.play.dq
        if self.sensed is not None:
            q[PLANNED] += self.sensed.dq
        if self.true_boom:
            q[1] = self.boom_pitch()
        return q

    def boom_pitch(self):
        """True pitch of the boom's end: joint, --statics' angle error, spring under the load."""
        q = self.plant.q
        d2, _ = self.elastic._structure(dict(zip(NAMES, q)), 0.0)
        return q[1] + d2 + self.springs.angles[1] + (self.imu.error if self.imu else 0.0)

    def _sense(self):
        if self.sensed is not None:
            q = self.plant.q[PLANNED]
            q[1] = q[1] if self.play is None else self.play.encoder
            self.sensed.update(q, self.plant.dq[PLANNED])

    def feedback(self):
        """Planned joints and rates as the JTC reads them."""
        q, dq = self.plant.q[PLANNED], self.plant.dq[PLANNED]
        if self.play is not None:
            q[1], dq[1] = q[1] - self.play.dq, dq[1] - self.play.dv
        if self.sensed is not None:
            q, dq = q + self.sensed.dq, dq + self.sensed.dv
        if self.true_boom:
            q[1] = self.boom_pitch()
            dq[1] = self.plant.dq[1] + (0.0 if self.sensed is None else self.sensed.dv[1])
        return q, dq

    def rail_slew(self, on):
        """--lever slew-ideal: the column follows its reference whatever pushes; off: standing in its friction."""
        dof, m = self.plant._planned_dof[0], self.model
        if on and self.rail is None:
            self.rail, self.armature, self.pressed = float(self.plant.q[0]), m.dof_armature[dof], 0
            m.dof_armature[dof] = 1e9
        elif not on and self.rail is not None:
            self.rail, m.dof_armature[dof] = None, self.armature
            self.data.qvel[dof] = 0.0
            self.plant.forward()
            slew = self.chain.actuator
            x = float(self.plant.h_eff[0]) + slew.p["zero"]
            slew.pressures(max(x, 0.0), max(-x, 0.0))

    def _rail(self, h):
        """Slew rate for this tick; first contact in a stroke ends it (5 % of the weight for 0.1 s)."""
        if self.jtc_on:
            self.rail = float(self.track.sample(self.t + h)[0][0])
        stroke = self.watch is not None and self.watch.max_above > 0.0
        self.pressed = self.pressed + 1 if stroke and self.support() > 0.05 * MASS * 9.81 else 0
        if self.pressed >= 10:
            self.rail_slew(False)
        else:
            self.data.qvel[self.plant._planned_dof[0]] = (self.rail - self.plant.q[0]) / h

    def fk_tcp(self):
        """Rigid FK of K8 TCP at the reported joints: what planner, JTC and BT see."""
        R = self.data.xmat[self.tcp].reshape(3, 3)
        return self.data.xpos[self.tcp] + self.d_p, self.d_R @ R

    def to_truck(self, p, back=False):
        """Point (or x, y, z, yaw) in the sim's ground frame -> as lidar and encoders, on the tilted truck, have it."""
        base = self.springs.angles[0]
        return np.r_[springs.to_truck(p, -base if back else base, self.plant.q[0]), p[3:]]

    @property
    def blocks(self):
        """Blocks in the jaws or set down, as perception wants them."""
        return {
            i: {"pose": self.block_pose(i), "size": SIZE,
                "occluder": self.occluder if i == self.carried else None}
            for i in self.ids
            if self.where[i] != "parked"
        }

    def crane_state(self):
        p, R = self.fk_tcp()
        return {
            "t": self.t,
            "q": self.plant.q,
            "q_believed": self.q,
            "dq": self.plant.dq,
            "tcp": p,
            "tcp_R": R,
            "payload_kg": self.payload,
            "slew_direction": self.slew_direction,
        }

    def support(self):
        """Upward contact force on the grasped block, N."""
        m, d, mj = self.model, self.data, self.mj
        hand, f6, fz = set(self.hand_geoms), np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in hand or c.geom2 in hand:
                mj.mj_contactForce(m, d, i, f6)
                f = c.frame.reshape(3, 3).T @ f6[:3]  # on geom2, world
                fz += f[2] if c.geom2 in hand else -f[2]
        return fz

    def boom_effort(self):
        return float(self.data.qfrc_applied[self.plant._planned_dof[1]])

    def lever(self):
        """Horizontal distance block centre (rigid, hanging) to the boom pivot, m."""
        return float(
            np.hypot(*(self.fk_tcp()[0][:2] - self.data.xanchor[self.boom][:2]))
        )

    def tick(self):
        p, chain, h = self.plant, self.chain, self.chain.step_s
        if self.fade is not None:
            t0, span, F, M = self.fade
            k = max(0.0, 1.0 - (self.t - t0) / span)
            c = self.data.xipos[self.mount]
            self.data.xfrc_applied[self.mount] = k * np.r_[F, M - np.cross(c, F)]  # M about c
            if k == 0.0:
                self.fade = None
        q, dq = self.feedback()
        mpc = self.mpc if self.mpc is not None and self.mpc.on else None
        track = self.track if mpc is None else mpc.update(self, q, dq)
        q_ref, dq_ref, _ = track.sample(self.t)
        _, dq_next, eff_next = track.sample(self.t + h)
        if self.jtc_on:
            u = chain.loop.step(
                q_ref,
                dq_ref,
                q,
                dq,
                feedforward=chain.ff_scale * (dq_next - dq_ref) + eff_next,
            )
        else:
            u = np.zeros(len(PLANNED))
        if self.slew_shut:
            u[0] = 0.0
        if mpc is not None:
            mpc.record(self, u)
        if getattr(self.options, "act_descent", False):
            chain.actuator.observe_load(self.load / self.payload if self.payload else None)
        if self.springs is not None:
            self.springs.update()
        if self.rail is not None:
            self._rail(h)
        if self.imu is not None:
            self.imu.update(h)
        if self.drive is not None:
            self.drive.update(h)
        p.drive(chain.actuator, chain.psi.apply(u), h)
        self.t += h
        if abs(p.dq[0]) > 2e-3:
            self.slew_direction = int(np.sign(p.dq[0]))
        unloading = False
        if self.carried is not None and getattr(
            self.elastic, "tip_reading_offset", None
        ):
            target = np.clip(MASS - self.support() / 9.81, 0.0, MASS)
            self.load += h / LOAD_TAU * (target - self.load)
            unloading = self.load < MASS - 1.0  # elastic every tick while it sets down
        if unloading or round(self.t / h) % 10 == 0:
            self._elastic()
        if self.play is not None:
            self.play.update(p.q[1])
        self._sense()
        if self.play is not None:
            self._believe()
        tcp, R = self.fk_tcp()
        pose = self.block_pose(self.carried) if self.carried else np.full(4, np.nan)
        self.log.append(
            np.r_[
                self.t,
                tcp,
                R.ravel(),
                pose,
                self.q,
                p.dq[PASSIVE],
                q_ref,
                self.boom_effort(),
                self.load,
                u,
                *([] if self.springs is None else self.springs.angles),
                *([] if getattr(self.options, "slew_one", None) is None else chain.actuator.chambers_bar()),
            ]
        )
        if self.watch is not None:
            self.watch.update(self)

    def go(self, times, q, dq, effort=None):
        """Hand the JTC a new trajectory, starting now (planned five columns)."""
        self.track = Track(self.t, times, q, dq, effort, *self.feedback())

    def stop(self):
        """Goal cancelled: the JTC holds where the machine stands."""
        self.track = Track.hold(self.t, self.feedback()[0])

    def controller(self, on):
        """SwitchController: PID reset; on: hold where the machine stands; off: u = 0 into Psi."""
        self.jtc_on = on
        self.chain.loop.reset()
        if on:
            self.stop()

    def hold_k(self, scale):
        """--hold-k-scale: C3 k x scale per planned axis while the release holds; None: as fitted."""
        c3 = self.chain.actuator
        while not isinstance(c3, C3Actuator):
            c3 = vars(c3).get("inner") or vars(c3).get("layer")
        c3.k_fitted = getattr(c3, "k_fitted", c3._k)
        c3._k = c3.k_fitted if scale is None else c3.k_fitted * np.asarray(scale, float)


LOG = {
    "t": 0,
    "tcp": slice(1, 4),
    "R": slice(4, 13),
    "block": slice(13, 17),
    "q": slice(17, 25),
    "dq_u": slice(25, 27),
    "q_ref": slice(27, 32),
    "effort": 32,
    "load": 33,
    "u": slice(34, 39),  # JTC output, before Psi
    "springs": slice(39, 43),  # --elastic-joints: base, boom, tele, slew, rad
    "slew_one": slice(43, 46),  # --slew-one: chambers A, B, bar; inlet flow with sign, rad/s
}


class LoadOff:
    """
    WaitForLoadOff: boom effort drops by drop x m g r below its first 0.5 s median for 0.1 s.

    Height (rigid FK, block GRIP_Z straight under the TCP) gates it: early contact over
    max_above (-1: the descent watch, any load-off), failure under -floor.
    """

    def __init__(self, target_z, drop=0.8, max_above=0.10, floor=0.25):
        self.target_z, self.drop, self.max_above, self.floor = (
            target_z,
            drop,
            max_above,
            floor,
        )
        self.window, self.reference, self.since = [], None, None
        self.t0, self.lowest, self.state = (
            None,
            np.inf,
            None,
        )  # None running, else landed/early/floor

    def update(self, world):
        if self.state is not None:
            return
        t = world.t
        self.t0 = t if self.t0 is None else self.t0
        if world.place_of is not None and world.place_of.tracked:
            above = world.place_of.block()[2] - self.target_z
        else:
            above = world.fk_tcp()[0][2] - GRIP_Z - self.target_z
        self.lowest = min(self.lowest, above)
        if above < -self.floor:
            self.state = "floor"
            return
        effort = world.boom_effort()
        if t - self.t0 < 0.5:
            self.window.append(effort)
            return
        if self.reference is None:
            self.reference = float(np.median(self.window))
        if self.reference - effort < self.drop * world.payload * 9.81 * world.lever():
            self.since = None
            return
        self.since = t if self.since is None else self.since
        if t - self.since >= 0.1:
            self.state = "early" if self.lowest > self.max_above else "landed"
