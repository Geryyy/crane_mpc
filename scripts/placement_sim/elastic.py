"""
Truth vs rigid FK: elastic boom, payload droop, tip-sensor offset (issue 363, task 2).

The controller, planner and BT run the rigid /robot_description. The crane is not rigid:

- theta2 reads 2.3 % short about 0.9 rad (encoder gain or self-weight compliance, same effect),
- the telescope bends under self-weight (hardware polynomial, -2..-9 mrad),
- 880 kg droops the boom joint and bends the telescope further, both growing with reach,
- the tip angle comes from IMU16 - IMU15, so it is measured against the *bent* telescope, plus a
  constant zero.

All fitted on 11-18 data: wiki/labday_2026-11-18_error_sources.md section 6 (model F) and
~/cbs_replay_1118/passive_fit. q is the joint vector as /joint_states reads it (name -> value).
Offsets are in K0 (the sim's world); truck tilt is ignored (20 mrad on 11-18, 2 % of the offset).

Plant use: MuJoCo is rigid, so its pendulum hangs plumb on the rigid chain. Report
q6 + tip_reading_offset(q, payload) to the controller; the true TCP is then
rigid FK(reported q) + truth_offset(reported q, payload), and the block hangs IN_AIR_HANG under
it. truth_offset's absolute level was fitted jointly with the hang (grasp offset per grasp), so it
only matches the field with that hang: with the BT's nominal 1.05 m the block sits 35 mm too low
and a 7 m landing reads 127 mm high at the gate instead of the field's 84.
"""

import numpy as np

S2 = 0.0229  # theta2 gain error about 0.9 rad, model F, CI [14.5, 32.8] permil
A2 = 0.00068  # theta2 offset at 0.9 rad, model F, CI [-4.1, +7.2] mrad
BEND = (
    0.01695,
    0.02292,
)  # hardware telescope_bending fitted on 11-18 /joint_states, 0.03 mrad rms
DROOP = (
    2.84e-3,
    0.24e-3,
)  # boom droop at 880 kg: rad + rad/m reach, IMU13 step at 26 load-offs
TELE_LOAD = (
    0.84e-3  # telescope bend at 880 kg, rad/m reach beyond 3.3 m, IMU15-IMU14 step
)
TIP_ZERO = (
    0.0174  # tip reads above plumb, 55 static hangs; 26.7 mrad before the bend term
)
SLIP_Z = 0.0256  # m, block lower in the jaws after lift, model F, CI [19, 32] mm
HANG_CAPTURE = 0.989  # m, block centre under the true TCP at the ground capture, model F, sd 46 mm
IN_AIR_HANG = HANG_CAPTURE + SLIP_Z  # the true hang to pair with truth_offset, not the BT's 1.05
PAYLOAD_REF = 880.0  # kg, load terms scale linearly in mass
LATERAL_K = (
    35e3  # N/m at the tip, sideways; passive fit, tilt armature 650 kg m^2 equivalent
)

D4 = 3.157001602823  # telescope base length, URDF dh_trans4
TERMS = {"gain": 1.0, "self_weight": 1.0, "payload": 1.0}  # configure(); tip zero, hang stay
MODEL_F = {"S2": S2, "A2": A2, "TIP_ZERO": TIP_ZERO, "IN_AIR_HANG": IN_AIR_HANG}


def configure(scales=None, statics=None):
    """
    Scale the structure terms: theta2 gain (S2, A2), self-weight bend, payload droop and bend.

    statics: --statics file; its boom gain error, zero, tip zero and hang replace model F's (None: model F).
    """
    s = statics
    globals().update(MODEL_F if s is None else {
        "S2": s["S2"], "A2": s["A2_rad"], "TIP_ZERO": s["TIP_ZERO_rad"],
        "IN_AIR_HANG": s["HANG_CAPTURE_m"] + s["SLIP_Z_m"],  # at HANG_REACH_m; run_wall.hangs: per grasp
    })
    unknown = set(scales or {}) - set(TERMS)
    if unknown:
        raise ValueError(f"unknown terms {sorted(unknown)}, known {list(TERMS)}")
    TERMS.update(dict.fromkeys(TERMS, 1.0), **(scales or {}))


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _fk(q1, q2, q3, bend, q4, q6, q7, q8):
    """Tip pivot and TCP in K0, chain of the 11-18 /robot_description (K0 -> K8_tool_center_point)."""
    R, p = np.eye(3), np.zeros(3)

    def move(xyz=(0, 0, 0), rot=None):
        nonlocal R, p
        p = p + R @ np.asarray(xyz, float)
        if rot is not None:
            R = R @ rot

    move(rot=_rz(q1))
    move((-0.18, 0, 2.425), _rx(np.pi / 2) @ _rz(q2))
    move((3.49288333, 0, 0), _rz(q3))
    move((-0.3925, 0, 0), _rx(np.pi / 2) @ _ry(bend))
    move((0, 0, D4 + 2 * q4), _rx(-np.pi / 2))  # q5 mimics q4
    tip = p
    move(rot=_rz(q6))
    move((-0.223, 0, 0), _rx(-np.pi / 2) @ _rz(q7))
    move(rot=_rx(-np.pi / 2) @ _rz(q8))
    move((0, 0, 0.7218 + 0.0487))
    return tip, p


def _args(q, theta2=None, bend=0.0, theta6=None):
    return (
        q["theta1_slewing_joint"],
        q["theta2_boom_joint"] if theta2 is None else theta2,
        q["theta3_arm_joint"],
        bend,
        q["q4_big_telescope"],
        q["theta6_tip_joint"] if theta6 is None else theta6,
        q["theta7_tilt_joint"],
        q["theta8_rotator_joint"],
    )


def bending(q):
    """Self-weight telescope bending, rad (the hardware's predict_elasticity, payload-free)."""
    q4, a = q["q4_big_telescope"], q["theta2_boom_joint"] + q["theta3_arm_joint"]
    return -(BEND[0] * q4**2 + BEND[1] * q4 * np.sin(a)) / (D4 + 2 * q4)


def _structure(q, payload):
    """Boom angle error and total telescope bend of the true crane, rad."""
    tip, _ = _fk(*_args(q))
    reach = np.hypot(tip[0], tip[1])
    g, w, load = TERMS["gain"], TERMS["self_weight"], TERMS["payload"] * payload / PAYLOAD_REF
    d2 = g * (A2 + S2 * (q["theta2_boom_joint"] - 0.9)) - load * (DROOP[0] + DROOP[1] * reach)
    b = w * bending(q) - load * TELE_LOAD * max(reach - 3.3, 0.0)
    return d2, b


def truth_offset(q, payload):
    """Return true TCP - rigid-FK TCP in K0, m, for q as /joint_states reads it and payload in kg."""
    d2, b = _structure(q, payload)
    _, true = _fk(
        *_args(q, q["theta2_boom_joint"] + d2, b, q["theta6_tip_joint"] - TIP_ZERO)
    )
    _, rigid = _fk(*_args(q))
    return true - rigid


def tip_reading_offset(q, payload):
    """Return what the tip sensor adds to a pendulum hanging plumb on the rigid chain, rad."""
    d2, b = _structure(q, payload)
    return TIP_ZERO - d2 - b


def lateral_stiffness(q, payload):
    """Sideways (boom-plane normal) stiffness at the tip, N/m; one number, pose dependence unmeasured."""
    return LATERAL_K
