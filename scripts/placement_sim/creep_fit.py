#!/usr/bin/env python3
"""
Slew creep refit on the 11-18 place segments, the chain as the sim runs it with the creep off.

    ./creep_fit.py ~/cbs_replay_1118 [--chain-hyst 4,0.5714 ...]   # train 8 + held out, per segment

Per segment: mean recorded - simulated slew velocity while the boom is commanded down and
|u_sw| < 2 mrad/s (actuation.py `--chain-creep`). Fit = mean, sd (ddof 1) over the train segments;
held out (replay) and run2 c1_b0 (no load-off) are listed, not fitted.
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import replay
from replay import PLANNED

HELD_OUT = (
    "run1_c0_b2",
    "run3_c0_b1",
    "run5_c0_b0",
    "run2_c1_b0",
)  # replay holdouts, no load-off
CHAIN = [
    "--act-chain",
    "--chain-axes",
    "sw",
    "--chain-band",
    "--chain-hyst",
    "--act-map",
    "--act-delay",
    "--act-stick",
]  # study.py CHAIN + EMPIRICAL, creep off
U_SW = 2e-3  # rad/s


def rate(path, flags):
    with contextlib.redirect_stdout(io.StringIO()):
        options = replay_options([str(path), *CHAIN, *flags])
        segment = replay.load_segment(path)
        _, sim_dq, _, _ = replay.replay(segment, options)
    u = np.where(segment["active"][:, None], segment["u"], 0.0)
    k = segment["active"] & (u[:, 1] < 0) & (np.abs(u[:, 0]) < U_SW)
    d = segment["dq"][k, PLANNED[0]] - sim_dq[k, PLANNED[0]]
    return 1e3 * d.mean() if k.any() else np.nan, int(k.sum())


def replay_options(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("segment", type=Path)
    replay.harness.add_arguments(parser)
    replay.actuation.add_arguments(parser)
    replay.passive.add_arguments(parser)
    parser.set_defaults(payload_mass=None, payload_com=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root, flags = Path(argv[0]).expanduser(), argv[1:]
    rows = []
    for path in sorted(root.glob("*_place.npz")):
        key = path.stem.split("-")[-1].removesuffix("_place")
        r, n = rate(path, flags)
        rows.append((key, key not in HELD_OUT, r, n))
        print(
            f"{key:12s} {'train' if key not in HELD_OUT else 'held '} {r:+6.2f} mrad/s  n {n}",
            flush=True,
        )
    train = np.array([r for _, t, r, _ in rows if t and np.isfinite(r)])
    print(
        f"train {len(train)}: N({train.mean():.2f}, {train.std(ddof=1):.2f}) mrad/s  "
        f"flags {' '.join(flags) or '-'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
