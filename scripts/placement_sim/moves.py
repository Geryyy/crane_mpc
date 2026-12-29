"""
Moves of the placement sim: planner transfers, grip-server grip moves.

A2B transfers from the planner, grip moves from the deployed grip server's own
`grip_trajectory.py` (quintic, straight in task space, telescope pinned) on a numeric IK over
the planner's rigid model. All K0; targets are block centres.
"""

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "wire_chain"))
sys.path.insert(
    0, str(SCRIPTS.parents[1] / "concrete_block_motion_planning" / "scripts")
)

import grip_trajectory as gt  # noqa: E402
import harness  # noqa: E402
import replay  # noqa: E402
from crane_model import Frame  # noqa: E402
from crane_model.model import Payload  # noqa: E402
from crane_planning import Planner, Start  # noqa: E402
from crane_planning.geometry import yaw_of  # noqa: E402
from harness import ACTUATED, PASSIVE, PLANNED  # noqa: E402
from world import GRIP_Z, MASS, wrap  # noqa: E402

A2B_TCP_Z = 1.58  # m K0, TCP at the end of the 11-18 place transfers (replay segments)
IK_JOINTS = [0, 1, 2, 6]  # telescope pinned, as the grip server does


class Moves:
    def __init__(self, options):
        plan_example = harness.tune_planner.plan_example
        self.planner = Planner(
            plan_example.description(), plan_example.configure(options)
        )
        self.model = self.planner.model
        self.cfg = gt.GripTrajectoryConfig()
        if getattr(options, "crane_settings", False):
            self.cfg.lift_height = 1.5  # m, 18 Nov grip_traj_server log
        self.deployed_ik = None
        if getattr(options, "grip_ik", "seed") == "deployed":
            import deployed_ik

            package = SCRIPTS.parents[1] / "concrete_block_motion_planning"
            self.deployed_ik = deployed_ik.solver(package)
        self.speed_scale = options.speed_scale
        com = np.asarray(replay.PAYLOAD_COM, float)
        self.payload = Payload(
            MASS, com, Payload.box_inertia(MASS, replay.PAYLOAD_BOX), True
        )

    def _pose(self, q):
        pose = self.model.forward_kinematics(q, Frame.MOUNTING_BASE, Frame.TCP)
        import pinocchio as pin

        R = pin.XYZQUATToSE3(np.r_[pose.position_m, pose.orientation_xyzw]).rotation
        return np.asarray(pose.position_m), yaw_of(R)

    def _hung(self, q):
        q = np.array(q, float)
        q[PASSIVE] = self.model.passive_equilibrium(q[ACTUATED])
        return q

    def fk(self, q):
        """TCP position, the grip server's fk_fn: the measured state as given."""
        return self._pose(q)[0]

    def ik(self, xyz, yaw, seed, fixed_joints=None):
        """Hanging TCP at (xyz, yaw); telescope held at the pinned value, else the seed's
        (--grip-ik deployed: the deployed grip server's own pick)."""
        q = np.array(seed, float)
        if fixed_joints:
            q[3] = next(iter(fixed_joints.values()))
        elif self.deployed_ik is not None:
            s = q.copy()
            s[6] = np.arctan2(np.sin(s[6]), np.cos(s[6]))  # grip server _get_q0
            pick = self.deployed_ik(np.asarray(xyz, float), yaw, s)
            if pick is None:
                return None
            q[3] = pick[3]

        def residual(q):
            p, y = self._pose(self._hung(q))
            return np.r_[p - xyz, wrap(y - yaw)]

        for _ in range(40):
            r = residual(q)
            if np.linalg.norm(r) < 1e-6:
                break
            J = np.empty((4, len(IK_JOINTS)))
            for k, j in enumerate(IK_JOINTS):
                nudged = q.copy()
                nudged[j] += 1e-6
                J[:, k] = (residual(nudged) - r) / 1e-6
            q[IK_JOINTS] -= np.linalg.lstsq(J, r, rcond=None)[0]
        return self._hung(q) if np.linalg.norm(residual(q)) < 1e-4 else None

    def grip(self, q0, block_xyz, tool_yaw, phase, slow_down):
        """Grip-server trajectory (times, q8, dq8) to a block centre, or None."""
        target = (
            np.zeros(3) if block_xyz is None else np.r_[block_xyz] + [0.0, 0.0, GRIP_Z]
        )
        res = gt.compute_grip_trajectory(
            q0,
            target,
            tool_yaw,
            phase,
            slow_down,
            self.ik,
            self.fk,
            self.cfg,
            gripper_index=7,
        )
        return (res.times, res.q_traj, res.qd_traj) if res.success else None

    def a2b(self, q, dq_u, block_xyz, tool_yaw, com=None):
        """Planner transfer loaded to a block centre: (times, q8, dq8, effort8) or raises.
        com: load position told to the planner, m in K8; default centred."""
        start = Start(
            q=np.asarray(q, float), dq_a=np.zeros(len(PLANNED)), dq_u=np.asarray(dq_u)
        )
        goal = np.asarray(block_xyz, float) + np.array([0.0, 0.0, GRIP_Z])
        payload = self.payload
        if com is not None:  # crane_planning a2b.py: a point mass
            payload = Payload(MASS, com, np.zeros((3, 3)), True)
        plan = self.plan = self.planner.plan(
            start,
            goal,
            tool_yaw,
            payload=payload,
            scene=[],
            avoid_collisions=True,
            speed_scale=self.speed_scale,
        )
        return plan.time, plan.q, plan.dq, np.asarray(plan.effort)
