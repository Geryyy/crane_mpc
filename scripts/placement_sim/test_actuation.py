import argparse

import numpy as np
import pytest

actuation = pytest.importorskip("actuation")


class Inner:
    def reset(self, tau, u):
        pass


@pytest.mark.parametrize("direction", (1, -1))
def test_hysteresis_closes_per_direction(direction):
    parser = argparse.ArgumentParser()
    actuation.add_arguments(parser)
    chain = actuation.Chain(Inner(), parser.parse_args(["--act-chain", "--chain-hyst", "0.5,1"]),
                            0.01)
    chain.sp = lambda u: u  # set velocity straight in
    side = int(direction < 0)
    ramp = np.r_[np.linspace(0.0, 0.03, 300), np.linspace(0.03, 0.0, 3000)]  # falling 1 sp/s
    v = np.array([chain.command(direction * x * np.eye(5)[0])[0] for x in ramp]) * direction
    closed = ramp[300 + np.argmax(v[300:] < actuation.EDGE_V)]
    expected = chain.edge[0, side] - (0.5, 7.0)[side] * 1e-3  # 0.5 x 1, 1 x 7 sp
    assert closed == pytest.approx(expected, abs=0.4e-3)  # dead time + lag: 0.2 sp
