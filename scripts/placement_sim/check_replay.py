#!/usr/bin/env python3
"""
replay.py on synthetic segments; exit 1 on a failed check.

1. round trip: a segment recorded off the plant itself under a known u, names
   shuffled, junk u where ctrl_active is false -- replay must reproduce it bit for bit.
2. slew step: constant small u from rest against the ideal ramp -- what C3 does at low |u|.
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import replay
from replay import PLANNED, TOOL_INDEX, harness

START = np.array([-0.2568, 0.6704, 0.5493, 1.0676, 0.3863, 1.5644, 5.0444, 0.40])
RATE_HZ = 100.0


def hanging():
    """START with the passive pair at the 880 kg block's equilibrium."""
    from crane_model.conventions import ACTUATED_INDICES, PASSIVE_INDICES, Tool
    from crane_model.model import CraneModel, Payload

    model = CraneModel(harness.description_xml(), Tool.PZS100)
    q = START.copy()
    load = Payload(880.0, replay.PAYLOAD_COM, valid=True)
    q[list(PASSIVE_INDICES)] = model.passive_equilibrium(
        q[list(ACTUATED_INDICES)], load
    )
    return q


def options(*extra):
    parser = replay.argparse.ArgumentParser()
    harness.add_arguments(parser)
    replay.passive.add_arguments(parser)
    parser.set_defaults(payload_mass=None, payload_com=None)
    return parser.parse_args(list(extra))


def write(path, t, q, dq, u, active, events):
    names = np.array(replay.canonical_joints() + ("q11_right_rail_joint",))
    order = np.random.default_rng(0).permutation(len(names))
    pad = np.zeros((len(t), 1))
    np.savez(
        path,
        t=t,
        names=names[order],
        q=np.hstack([q, pad])[:, order],
        dq=np.hstack([dq, pad])[:, order],
        u=u,
        ctrl_active=active,
        events=np.array(events, dtype=object),
        payload=880.0,
    )


def record(seconds, command, active):
    """Run the plant itself; the 'machine' a round trip must reproduce."""
    plant, fit, _ = replay.build(options(), 880.0)
    chain = harness.Chain(plant, START[TOOL_INDEX], options(), fit=fit)
    q0, dq0 = START.copy(), np.zeros(8)
    q0[4] += 0.05  # recorded sway as initial condition
    dq0[5] = 0.03
    plant.set_state(q0, dq0)
    chain.actuator.reset(tau=plant.h_eff, u=dq0[PLANNED])
    t = np.arange(int(seconds * RATE_HZ)) / RATE_HZ
    q, dq = np.empty((len(t), 8)), np.empty((len(t), 8))
    for i in range(len(t)):
        q[i], dq[i] = plant.q, plant.dq
        if i + 1 < len(t):
            u = command[i] if active[i] else np.zeros(5)
            plant.drive(chain.actuator, u, t[i + 1] - t[i])
    return t, q, dq


def round_trip(folder, seconds):
    n = int(seconds * RATE_HZ)
    t = np.arange(n) / RATE_HZ
    shape = np.array([0.05, 0.02, -0.03, 0.05, 0.2])  # rad/s, m/s
    u = shape * np.sin(2 * np.pi * t[:, None] / np.array([8.0, 11.0, 7.0, 13.0, 5.0]))
    active = (t < 0.4 * seconds) | (t > 0.6 * seconds)
    _, q, dq = record(seconds, u, active)
    u_file = np.where(active[:, None], u, 9.0)  # junk the replay must mask
    path = folder / "round_trip.npz"
    write(path, t, q, dq, u_file, active, {"stop": [0.4 * seconds]})
    begin = time.perf_counter()
    sim_q, sim_dq, _, _ = replay.replay(
        replay.load_segment(path), options("--start-hang", "recorded")
    )  # model hang shifts the start
    wall = time.perf_counter() - begin
    worst = max(np.abs(sim_q - q).max(), np.abs(sim_dq - dq).max())
    print(
        f"round trip {seconds:.0f} s: max |sim - rec| = {worst:.3g}, replay {wall:.1f} s wall"
    )
    return worst == 0.0


def slew_step(folder, u_slew):
    """u_slew for 5 s from rest, then 0; 'recorded' = the ideal ramp of the command."""
    t = np.arange(int(10 * RATE_HZ)) / RATE_HZ
    u = np.zeros((len(t), 5))
    u[t < 5.0, 0] = u_slew
    q = np.tile(hanging(), (len(t), 1))
    q[:, 0] += np.concatenate([[0.0], np.cumsum(u[:-1, 0]) / RATE_HZ])
    dq = np.zeros_like(q)
    dq[1:, 0] = u[:-1, 0]
    path = folder / f"slew_{u_slew}.npz"
    write(path, t, q, dq, u, np.ones(len(t), bool), {"stop": [5.0]})
    segment = replay.load_segment(path)
    sim_q, sim_dq, _, wrap = replay.replay(segment, options())
    scores = replay.score(segment, sim_q, sim_dq, wrap)
    error = sim_q[:, 0] - q[:, 0]
    settled = error[
        t > 7.0
    ].mean()  # C3 slew: a spring on the integral of u_f, no hold force
    print(
        f"slew u {u_slew} rad/s: dq 1.5-5 s {sim_dq[(t > 1.5) & (t < 5.0), 0].mean() / u_slew:.2f} u, "
        f"error at stop {1e3 * scores['slew_event_error']['stop'][0]:+.2f}, "
        f"final {1e3 * scores['joints']['sw']['final_q']:+.2f}, mean 7-10 s {1e3 * settled:+.2f} mrad"
    )
    return abs(settled) < 0.1 * u_slew * 5.0


def main() -> int:
    folder = Path(tempfile.mkdtemp())
    ok = round_trip(folder, 60.0)
    for u_slew in (0.001, 0.005, 0.02):
        ok &= slew_step(folder, u_slew)
    print("ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
