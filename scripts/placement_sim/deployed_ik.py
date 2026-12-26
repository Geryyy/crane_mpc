"""
The deployed grip server's own IK solve, without ROS (`--grip-ik deployed`).

`grip_traj_server_simple.GripTrajServerSimple._ik_solve` from the concrete_block_motion_planning
checkout next to crane_mpc, run unchanged: analytic IK, telescope picked off a 120-point grid by
the midrange + seed cost, pendulum settled (passive_steady_state_iterations 3, grip_traj_simple.yaml).
The ROS modules the file imports are stubbed; only the IK path runs.
"""

import importlib
import sys
import types
from pathlib import Path

ROS = ("rclpy", "rclpy.node", "builtin_interfaces.msg", "geometry_msgs.msg", "nav_msgs.msg",
       "sensor_msgs.msg", "tf2_ros", "trajectory_msgs.msg", "timber_crane_planning_interfaces.srv")


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _attr(attr):
    if attr.startswith("__"):
        raise AttributeError(attr)
    return type(attr, (), {"__init__": lambda self, *a, **k: None})


def _stub(name):
    try:
        importlib.import_module(name)
        return
    except ImportError:
        pass
    for k in range(1, name.count(".") + 2):
        part = ".".join(name.split(".")[:k])
        if part not in sys.modules:
            sys.modules[part] = types.ModuleType(part)
            sys.modules[part].__path__ = []
            sys.modules[part].__getattr__ = _attr


def solver(package_dir, iterations=3):
    """Return ik(xyz_k8, phi_tool, seed_q8, fixed=None) -> q8 or None, the deployed _ik_solve."""
    scripts = Path(package_dir) / "scripts"
    for name in ROS:
        _stub(name)
    sys.path.insert(0, str(scripts))
    sys.path.insert(0, str(Path(package_dir)))
    srv = importlib.import_module("grip_traj_server_simple")
    import pinocchio as pin

    s = srv.GripTrajServerSimple.__new__(srv.GripTrajServerSimple)
    s._joint_names = list(srv.CONTROLLED_JOINT_NAMES)
    s._gripper_index = len(s._joint_names) - 1
    s._passive_steady_state_iterations = iterations
    s._config = srv.create_crane_config()
    s._desc = srv.ModelDescription(s._config)
    s._ik_solver = srv.AnalyticIKSolver(s._desc, s._config, srv.DEFAULT_CRANE_GEOMETRY)
    s._eq_pin_data = s._desc.model.createData()
    s._pin = pin
    s.get_logger = _Log
    return s._ik_solve
