import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import elastic as el  # noqa: E402

# 11-18 run5 c0_b0, the gate's false trigger: pickup at 4.3 m, load-off at 7.0 m reach
PICK = dict(
    theta1_slewing_joint=-0.3557,
    theta2_boom_joint=0.9477,
    theta3_arm_joint=-0.3086,
    q4_big_telescope=0.7706,
    theta6_tip_joint=0.9484,
    theta7_tilt_joint=1.553,
    theta8_rotator_joint=5.9239,
)
LOAD_OFF = dict(
    theta1_slewing_joint=-0.5397,
    theta2_boom_joint=0.5919,
    theta3_arm_joint=0.4506,
    q4_big_telescope=1.0421,
    theta6_tip_joint=0.5204,
    theta7_tilt_joint=1.5613,
    theta8_rotator_joint=4.1711,
)


def plumb(q2, q3, q4):
    return dict(
        theta1_slewing_joint=0.3,
        theta2_boom_joint=q2,
        theta3_arm_joint=q3,
        q4_big_telescope=q4,
        theta6_tip_joint=np.pi / 2 - q2 - q3,
        theta7_tilt_joint=np.pi / 2,
        theta8_rotator_joint=0.0,
    )


def test_far_placement_fk_rises_like_the_field():
    rise = el.truth_offset(PICK, 0)[2] - el.truth_offset(LOAD_OFF, 0)[2]
    assert 0.060 < rise < 0.110  # field: FK - lidar z +97 mm at this load-off


def test_payload_droop_grows_with_reach():
    poses = [plumb(1.1, -0.3, 0.6), plumb(0.9, 0.0, 1.0), plumb(0.6, 0.35, 0.85)]
    reach = [np.hypot(*el._fk(*el._args(q))[0][:2]) for q in poses]
    dz = [el.truth_offset(q, 880.0)[2] - el.truth_offset(q, 0.0)[2] for q in poses]
    slope = np.polyfit(reach, dz, 1)[0]
    assert (
        all(d < 0 for d in dz) and -0.013 < slope < -0.005
    )  # field: load adds ~ -8 mm/m


def test_pendulum_stays_plumb_when_the_plant_reports_the_tip_sensor():
    q = plumb(0.8, 0.1, 0.9)
    for payload in (0.0, 880.0):
        tip, tcp = el._fk(*el._args(q))
        reported = dict(
            q,
            theta6_tip_joint=q["theta6_tip_joint"] + el.tip_reading_offset(q, payload),
        )
        d2, b = el._structure(reported, payload)
        tip_true, _ = el._fk(*el._args(reported, reported["theta2_boom_joint"] + d2, b))
        tcp_true = el._fk(*el._args(reported))[1] + el.truth_offset(reported, payload)
        np.testing.assert_allclose(tcp_true - tip_true, tcp - tip, atol=1e-4)


def test_far_landing_reads_high_at_the_gate_like_the_field():
    gate = -el.truth_offset(LOAD_OFF, 880.0)[2] + el.IN_AIR_HANG - 1.05  # BT: rigid FK - 1.05
    assert 0.060 < gate < 0.110  # field +84 mm, landing_gate_1118.csv; 1.05 hang gave +127


def test_payload_term_off_leaves_no_load_dependence():
    el.configure({"payload": 0.0})
    try:
        np.testing.assert_allclose(el.truth_offset(LOAD_OFF, 880.0), el.truth_offset(LOAD_OFF, 0.0))
    finally:
        el.configure()
    assert el.truth_offset(LOAD_OFF, 880.0)[2] < el.truth_offset(LOAD_OFF, 0.0)[2]
