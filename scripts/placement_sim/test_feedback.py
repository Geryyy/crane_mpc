import json
from pathlib import Path

import numpy as np
import pytest

feedback = pytest.importorskip("feedback")
NOISE = json.loads((Path(__file__).parent / "feedback_noise_1118.json").read_text())


def run(noise, smooth, n=6000, rate=0.0):
    f = feedback.Feedback(noise, np.random.default_rng(1), smooth)
    q, dq = np.array([0.3, 0.6, 0.2, 0.5, 0.1]), np.full(5, rate)
    out = []
    for k in range(n):
        f.update(q + 0.01 * k * dq, dq)
        out.append(np.r_[f.dq, f.dv])
    return np.array(out[500:])


def test_no_noise_reads_the_truth():
    assert np.abs(run(None, False, 900, 0.01)).max() == 0.0
    assert np.abs(run(None, True, 900, 0.01)).max() < 1e-9  # constant speed: no lag


def test_noise_at_rest_as_on_the_crane():
    x = run(NOISE, False)
    # /joint_states at standstill, 18 Nov: speed sd 2.2, 1.7, 2.5 (slew, boom, arm), 2.9 (rotator) mrad/s
    assert 1e3 * x[:, [5, 6, 7, 9]].std(0) == pytest.approx([1.8, 1.7, 2.5, 2.9], rel=0.25)
    assert np.abs(x[:, 5].mean()) < 1e-4  # bias removed
    assert 1e3 * x[:, 0].std() < 0.05
