"""
Passive pair (tip, tilt) and its start state for the replay (issue 363 step 0).

Plant: joint friction, damping and armature of theta6/theta7 set on the MuJoCo
model at build time; `--truck-tilt` turns gravity by the recorded truck pitch/roll.
Start: `--start-hang model` puts the pair at the model's hang for the recorded
pose plus the recorded swing about the recorded hang, so the static offset
(recorded - model) is not a kick; `recorded` starts at the raw encoder values.
"""

import numpy as np
from crane_model.conventions import PASSIVE_INDICES

PASSIVE = list(PASSIVE_INDICES)
FRICTION = (45.0, 25.0)  # N m, Coulomb pin friction; more: faster decay, small swings stick
DAMPING = (12.2, 12.2)  # N m s/rad, viscous
ARMATURE = (0.0, 0.0)  # kg m^2; tilt 650 stands in for lateral boom compliance C3 does not give
HANG_S = 2.8  # s, about one period: the recorded hang is the mean over it


def add_arguments(parser) -> None:
    group = parser.add_argument_group("passive pair (tip tilt)")
    group.add_argument("--passive-friction", type=float, nargs=2, default=FRICTION,
                       metavar="NM", help="Coulomb friction, N m")
    group.add_argument("--passive-damping", type=float, nargs=2, default=DAMPING,
                       metavar="NMS", help="viscous damping, N m s/rad")
    group.add_argument("--passive-armature", type=float, nargs=2, default=ARMATURE,
                       metavar="KGM2", help="extra inertia, kg m^2")
    group.add_argument("--start-hang", choices=("model", "recorded"), default="model",
                       help="model: model hang + recorded swing; recorded: raw encoders")
    group.add_argument("--truck-tilt", action="store_true",
                       help="gravity from the segment's truck_pitch/truck_roll")


def apply(plant, options) -> None:
    """Friction, damping, armature onto the two passive dofs."""
    dof = plant._dof[PASSIVE]
    model = plant.model
    model.dof_frictionloss[dof] = getattr(options, "passive_friction", FRICTION)
    model.dof_damping[dof] = getattr(options, "passive_damping", DAMPING)
    model.dof_armature[dof] = getattr(options, "passive_armature", ARMATURE)
    plant._mj.mj_setConst(model, plant.data)


def gravity(pitch, roll, g=9.81):
    """Gravity in K0 for truck_pitch (axis -y), truck_roll (axis -x); K0 is the truck yawed pi."""

    def rot(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        i, j = [k for k in range(3) if k != axis]
        r = np.eye(3)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        return r if axis != 1 else r.T

    return (rot(1, -pitch) @ rot(0, -roll) @ rot(2, np.pi)).T @ np.array([0.0, 0.0, -g])


def tilt(plant, segment, options) -> None:
    if getattr(options, "truck_tilt", False) and segment.get("truck") is not None:
        plant.model.opt.gravity[:] = gravity(*segment["truck"])


def hang(plant, q, iterations=20):
    """Passive angles where gravity on the pair vanishes at q's actuated pose (Newton)."""
    q = np.array(q, float)
    dof = plant._dof[PASSIVE]

    def bias(x):
        plant.set_state(x)
        return plant.data.qfrc_bias[dof].copy()

    for _ in range(iterations):
        force, stiffness = bias(q), np.zeros((2, 2))
        for j in range(2):
            nudged = q.copy()
            nudged[PASSIVE[j]] += 1e-5
            stiffness[:, j] = (bias(nudged) - force) / 1e-5
        step = np.linalg.solve(stiffness, -force)
        q[PASSIVE] += step
        if np.abs(step).max() < 1e-9:
            break
    return q[PASSIVE]


def static_offset(plant, segment):
    """Recorded minus model hang, mean over the first HANG_S (rad, tip tilt)."""
    t, q = segment["t"], segment["q"]
    rows = np.flatnonzero(t - t[0] < HANG_S)
    rows = rows[:: max(1, len(rows) // 28)]
    return np.mean([q[k, PASSIVE] - hang(plant, q[k]) for k in rows], axis=0)


def start(plant, segment, options):
    """(q0, offset): the start pose and the static offset taken out of it."""
    q0 = segment["q"][0].copy()
    if getattr(options, "start_hang", "model") == "recorded":
        return q0, np.zeros(2)
    offset = static_offset(plant, segment)
    q0[PASSIVE] -= offset
    return q0, offset
