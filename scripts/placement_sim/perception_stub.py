"""
Perception stub for the placement sim (issue 363): the truth, no error.

Poses are (x, y, z, yaw) in K0_mounting_base, block centre, yaw of the block's long axis.
`world` is `world.World`: `world.blocks` {id: {"pose", "size"}} for blocks in the jaws or set
down, `world.block_pose(id)` the true pose, `world.t` sim time. `crane_state`: dict t, q (true
canonical eight), q_believed (as the encoders report it), dq, tcp / tcp_R (rigid FK of
q_believed), payload_kg, slew_direction (+1/-1 last slew move, 0 none yet).
`mount`: "column" (as built) or "tip". `mode`: "absolute" (through FK and mount calibration, as
the 11-18 tree) or "relative" (only what does not cancel within one scan). None = no detection.
"""

import numpy as np


def measure_block(world, block_id, crane_state, mount, mode):
    return np.asarray(world.block_pose(block_id), float)


def measure_relative(world, grasped_id, target_id, crane_state, mount):
    """Grasped minus target pose from one scan, (dx, dy, dz, dyaw) in K0."""
    d = np.asarray(world.block_pose(grasped_id), float) - world.block_pose(target_id)
    d[3] = (d[3] + np.pi / 2) % np.pi - np.pi / 2  # block is 180 deg symmetric
    return d
