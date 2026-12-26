"""
Passive spring joints between the encoders and the block (`--elastic-joints`, off by default).

Four hinges behind the encoders; stiffness from 18 Nov (records/analysis_2026-11-18/attribution/
elastic_joints): the three in the boom plane from the set-downs (IMU minus encoder over the whole
unload), the slew torsion from the jaws' release (yaw less truck less encoder against the slew
cylinders' torque):
- base: the truck base tilting under the load, about a horizontal axis through K0 normal to the
  boom plane (truck pitch / roll as the slew projects them: the hinge turns with the slew), id11
- boom: arm and beyond turning about the boom pivot (the boom link stays with the encoder), id13
- tele: the telescope bending at its root on the arm (elastic's telescope_bended), id15 - id14;
  compliance grows with the stroke q4
- slew: the boom root and beyond turning about the slew axis above the encoder (column and the
  structure beyond lumped at the column top), id14 yaw - id11 - encoder
The springs carry the payload only: each tick their rest angle takes the unloaded crane's own
weight at the pose, the pendulum at its static hang (a rest angle following the swing would push
the springs with no reaction on the pendulum and feed the swing), so without a payload they stay
at 0 and elastic.py's self-weight bend stays the kinematic term it was. Damping is
stiffness-proportional, one time constant, set: not identified on 18 Nov (slew spring law
-0.003 [-0.014, +0.009] s).
"""

import copy

import numpy as np
from crane_model.mujoco_plant import _SCENE_XML, PASSIVE_INDICES

JOINTS = ("base_spring", "boom_spring", "tele_spring", "slew_spring")
K_BASE = 1.27e7  # N m/rad, [1.23, 1.33]e7
K_BOOM = 1.12e7  # N m/rad, [1.01, 1.27]e7
TELE = (-1.818e-7, 3.936e-7)  # compliance rad/(N m) = a + b q4 [m]
Q4_FLOOR = 0.6  # m, shortest 18 Nov set-down stroke: stiffer below is not measured
K_SLEW = 7.81e5  # N m/rad, [7.05, 8.95]e5
BETA = 0.005  # s, damping = BETA x stiffness
BOOM_PIVOT = (-3.49288333, 0.0, 0.0)  # m in moved_with_q3 (= K2_boom), URDF dh_trans2
SLEW_AXIS = (0.18, 0.0, 0.0)  # m in moved_with_q2, axis +y there = theta1's
KEEP = ("type", "axis", "pos", "range", "limited", "damping", "armature", "frictionloss",
        "stiffness", "springref", "ref", "actfrcrange", "actfrclimited", "margin", "group",
        "solref_limit", "solimp_limit")


def add_arguments(parser) -> None:
    parser.add_argument("--elastic-joints", action="store_true",
                        help="payload give as passive spring joints (base tilt, boom, "
                        "telescope bend, slew torsion)")


def _ahead(spec, body, mujoco, name, **kw):
    """A hinge ahead of the body's own joint, which is re-added to turn with it."""
    body = spec.body(body)
    own = body.first_joint()
    keep, own_name = {a: copy.copy(getattr(own, a)) for a in KEEP}, own.name
    spec.delete(own)
    body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, **kw)
    body.add_joint(name=own_name, **keep)


def add(spec, mujoco):
    """The four hinges into the crane spec before compile."""
    hinge = mujoco.mjtJoint.mjJNT_HINGE
    spec.body("moved_with_q1").add_joint(name=JOINTS[0], type=hinge, axis=[0, -1, 0])  # theta2's
    _ahead(spec, "moved_with_q2", mujoco, JOINTS[3], axis=[0, 1, 0], pos=list(SLEW_AXIS))
    _ahead(spec, "moved_with_q3", mujoco, JOINTS[1], axis=[0, 0, 1], pos=list(BOOM_PIVOT))
    spec.body("telescope_bended").add_joint(name=JOINTS[2], type=hinge, axis=[0, 1, 0])  # _fk's


def scenery(mujoco, xml):
    """mujoco_plant.with_scenery with the hinges, added on the crane's spec (radians) as world's."""
    scene = mujoco.MjSpec.from_string(_SCENE_XML)
    crane = mujoco.MjSpec.from_string(xml)
    add(crane, mujoco)
    scene.attach(crane, frame=scene.worldbody.add_frame(), prefix="")
    return scene.compile()


def to_truck(p, base, slew):
    """Point in K0 of the level truck (the sim's ground) -> as the truck tilted by the base spring sees it."""
    c, s, cb, sb = np.cos(slew), np.sin(slew), np.cos(base), np.sin(base)
    r, t = c * p[0] + s * p[1], -s * p[0] + c * p[1]  # r in the boom plane, outward
    r, z = r * cb + p[2] * sb, p[2] * cb - r * sb
    return np.array([c * r - s * t, s * r + c * t, z])


class Springs:
    """Stiffness, rest angle and damping of the hinges, kept up to date at the control tick."""

    def __init__(self, plant):
        mj, m = plant._mj, plant.model
        self.mj, self.model, self.plant = mj, m, plant
        ids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qpos = np.array([m.jnt_qposadr[j] for j in ids])
        self.dof = np.array([m.jnt_dofadr[j] for j in ids])
        self.jnt = np.array(ids)
        self.q4 = m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "q4_big_telescope")]
        self.unloaded = copy.deepcopy(m)  # the crane's own weight, no block
        self.scratch = mj.MjData(self.unloaded)
        self.kin = mj.MjData(m)
        self.bias = np.zeros(m.nv)
        self.pq, self.pd = (a[list(PASSIVE_INDICES)] for a in (plant._qpos, plant._dof))
        self.hang = None  # unloaded pendulum's static angles, one Newton step per call

    def stiffness(self, q4):
        a, b = TELE
        return np.array([K_BASE, K_BOOM, 1.0 / (a + b * max(q4, Q4_FLOOR)), K_SLEW])

    def _gravity(self, qpos):
        mj, d = self.mj, self.scratch
        d.qpos[:], d.qvel[:] = qpos, 0.0
        mj.mj_kinematics(self.unloaded, d)
        mj.mj_comPos(self.unloaded, d)
        mj.mj_rne(self.unloaded, d, 0, self.bias)
        return self.bias.copy()

    def own_weight(self, qpos):
        """Gravity bias of the unloaded crane at qpos's pose, pendulum hanging, on the springs."""
        self.unloaded.opt.gravity[:] = self.model.opt.gravity
        x = np.array(qpos, float)
        if self.hang is not None:
            x[self.pq] = self.hang
        force, stiffness = self._gravity(x)[self.pd], np.zeros((2, 2))
        for j in range(2):
            x[self.pq[j]] += 1e-5
            stiffness[:, j] = (self._gravity(x)[self.pd] - force) / 1e-5
            x[self.pq[j]] -= 1e-5
        x[self.pq] += np.linalg.solve(stiffness, -force)
        self.hang = x[self.pq].copy()
        return self._gravity(x)[self.dof]

    def update(self):
        """Stiffness at the stroke, damping with it, rest angle under the own weight (per tick)."""
        m, data = self.model, self.plant.data
        k = self.stiffness(data.qpos[self.q4])
        m.jnt_stiffness[self.jnt] = k
        m.dof_damping[self.dof] = BETA * k
        m.qpos_spring[self.qpos] = self.own_weight(data.qpos) / k

    def settle(self, iterations=6):
        """Springs at rest under the present load and pose, rates zero (the actuated pose held)."""
        mj, m, d = self.mj, self.model, self.plant.data
        d.qvel[self.dof] = 0.0
        for _ in range(iterations):
            self.update()
            mj.mj_forward(m, d)
            load = d.qfrc_bias[self.dof] - self.own_weight(d.qpos)  # payload's share, zero rate
            d.qpos[self.qpos] = -load / m.jnt_stiffness[self.jnt]
        mj.mj_forward(m, d)

    @property
    def angles(self):
        return self.plant.data.qpos[self.qpos].copy()

    def kinematic_offset(self, tcp, d2, bend):
        """True TCP - plant TCP: elastic's boom gain error d2 and self-weight bend, tip plumb."""
        mj, m, d = self.mj, self.model, self.kin
        d.qpos[:] = self.plant.data.qpos
        d.qpos[self.qpos[1]] += d2
        d.qpos[self.qpos[2]] += bend
        d.qpos[self.plant._qpos[4]] -= d2 + bend
        mj.mj_kinematics(m, d)
        return d.xpos[tcp] - self.plant.data.xpos[tcp]
