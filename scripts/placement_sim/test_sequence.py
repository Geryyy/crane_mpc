from types import SimpleNamespace

import numpy as np
import pytest

sequence = pytest.importorskip("sequence")  # moves: acados, crane_planning


class Jaws:  # stub world: FK TCP at 4 m on K0 x, records a move in the jaws
    t, moved = 0.0, np.zeros(2)

    def fk_tcp(self):
        return np.array([4.0, 0.0, 2.0]), np.eye(3)

    def shift_in_jaws(self, d):
        self.moved = d


@pytest.mark.parametrize("mode", [None, "scan", "motion", "mixed"])
def test_pickup_shift_is_the_pickup_to_place_offset_change(mode):
    seq = sequence.Sequence(
        Jaws(), None, SimpleNamespace(slow_down=1, pickup_shift=mode)
    )
    seq.ev, seq.bias, seq.block = {}, np.zeros(2), "b"
    seq.shift = np.array([0.01, 0.03]) if mode else np.zeros(2)
    seq.measure = lambda *a, **k: np.array(
        [4.1, 0.0, 1.0, 0.0]
    )  # block 0.1 m radially out
    A = np.array([0.0, 5.0])
    g = seq.pickup_offset()
    seq.move_in_jaws(A)
    change = sequence.radial(A) @ seq.w.moved - (
        g - [0.1, 0.0]
    )  # lidar - FK, place - pickup
    np.testing.assert_allclose(change, seq.shift, atol=1e-12)
