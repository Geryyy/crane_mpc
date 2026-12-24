#!/usr/bin/env python3
"""
wire_chain.py on the placement sim's plant: `actuation` between u and C3, `passive` on tip/tilt.

    ./kick_wire.py <wire_chain args> --act-chain --chain-axes sw --chain-band --act-map --act-delay --act-stick
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wire_chain"))
import actuation  # noqa: E402
import harness  # noqa: E402
import passive  # noqa: E402
import wire_chain  # noqa: E402


def main() -> int:
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)  # no --start -> --start-hang
    actuation.add_arguments(pre)
    passive.add_arguments(pre)
    layers, rest = pre.parse_known_args()

    class Calibrated(harness.Chain):
        def __init__(self, plant, q_tool, options, fit=None) -> None:
            state = plant.data.qpos.copy(), plant.data.qvel.copy()
            passive.apply(plant, layers)  # mj_setConst rewrites qpos with qpos0
            plant.data.qpos[:], plant.data.qvel[:] = state
            plant.forward()
            merged = argparse.Namespace(**{**vars(options), **vars(layers)})
            super().__init__(plant, q_tool, actuation.chain_options(merged), fit=fit)
            self.actuator = actuation.wrap(
                self.actuator, merged, plant.model.opt.timestep, plant=plant
            )

    harness.Chain = Calibrated
    return wire_chain.main(rest)


if __name__ == "__main__":
    sys.exit(main())
