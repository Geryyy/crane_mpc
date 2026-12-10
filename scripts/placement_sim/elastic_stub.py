"""
Elastic boom stub for the placement sim (issue 363): rigid crane, zero offset.

truth_offset(q, payload): TCP position truth minus rigid FK, m in K0_mounting_base, for `q`
{joint name: value} as the encoders report it and `payload` kg in the jaws. The sim shifts the
grasped block by it; planner, JTC, grip moves and load-off height keep seeing rigid FK.
Optional tip_reading_offset(q, payload), rad: added to the reported tip angle.
"""

import numpy as np


def truth_offset(q, payload):
    return np.zeros(3)
