#!/usr/bin/env python3
"""
Open-loop replay of a recorded segment through MuJoCo + C3 (issue 363 step 0).

    ./scripts/placement_sim/replay.py SEGMENT.npz [--json OUT] [--plot OUT.png] \
        [--plant hyd] [--k-scale ...] [--psi-gain-negative ...] [--payload-mass 0]

Segment npz: t (N), names (joint names as /joint_states), q, dq (N x len(names)),
u (N x 5, JTC output before Psi, planned order sw ha ka sa ro), ctrl_active (N),
events (dict name -> time or times, s on t's clock), payload (kg). Joints are
mapped by name; the gripper rail is optional. Plant flags are `harness`'s; the
planner/solver ones it also carries are ignored. `--payload-*` are the plant's.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wire_chain"))

import actuation  # noqa: E402
import crane_model.mujoco_plant as mujoco_plant  # noqa: E402
import harness  # noqa: E402
import hyd_plant  # noqa: E402
import passive  # noqa: E402
import springs  # noqa: E402
from crane_model.conventions import canonical_joints  # noqa: E402
from crane_model.mismatch import perturb_fit  # noqa: E402
from crane_model.mujoco_plant import TOOL_INDEX, MujocoPlant  # noqa: E402
from harness import PASSIVE, PLANNED  # noqa: E402
from wire_chain import RING_AXES, carry_payload  # noqa: E402

SCORED = PLANNED + PASSIVE  # canonical indices, labels RING_AXES
SLEW = 0
PAYLOAD_COM = (0.0, 0.0, 0.95)  # m in K8; lower: longer sway periods
PAYLOAD_BOX = (0.9, 0.6, 0.6)  # m
PERIOD_S = (1.5, 5.0)  # sway period search band; loaded pendulum 2.2-2.8 s
ZETA = (-0.05, 0.3)  # damping ratio search band; < 0 grows
STILL = 0.005  # rad/s, m/s, mean |dq|; planned joints slower are still
QUIET_S = 2.5  # shortest fitted window, ~1 period
FIT_S = 30.0  # fit at most this much of a window
FIT_DT = 0.05  # s, fit sample spacing
SWAY_FLOOR = 0.0015  # rad; smaller swings get no period or damping


def load_segment(path):
    """Read the npz and gather q, dq into canonical order by name."""
    raw = np.load(path, allow_pickle=True)
    names = [str(n) for n in raw["names"]]
    canonical = canonical_joints()
    columns = []
    for i, name in enumerate(canonical):
        if name in names:
            columns.append(names.index(name))
        elif i == TOOL_INDEX:
            columns.append(None)
        else:
            raise SystemExit(f"{path}: no joint '{name}' in names {names}")
    print("joint map (canonical <- npz column):")
    for name, col in zip(canonical, columns):
        print(
            f"  {name:22s} <- {'absent, 0' if col is None else f'{col} {names[col]}'}"
        )

    def gather(rows):
        rows = np.asarray(rows, float)
        out = np.zeros((len(rows), len(canonical)))
        for i, col in enumerate(columns):
            if col is not None:
                out[:, i] = rows[:, col]
        return out

    u = np.asarray(raw["u"], float)
    if u.shape[1] != len(PLANNED):
        raise SystemExit(
            f"u has {u.shape[1]} columns, want {len(PLANNED)} (sw ha ka sa ro)"
        )
    truck = [names.index(n) for n in ("truck_pitch", "truck_roll") if n in names]
    events = raw["events"].item() if "events" in raw else {}
    if isinstance(events, str):  # extract_replay stores json; keep the scalar event times
        events = {k: v for k, v in json.loads(events).items()
                  if k.startswith("t_") or k == "refly_starts"}
    return {
        "t": np.asarray(raw["t"], float),
        "q": gather(raw["q"]),
        "dq": gather(raw["dq"]),
        "u": u,
        "active": np.asarray(raw["ctrl_active"], bool),
        "events": {
            k: np.atleast_1d(np.asarray(v, float)).tolist() for k, v in events.items()
        },
        "payload": float(raw["payload"]) if "payload" in raw else 0.0,
        "rail": columns[TOOL_INDEX] is not None,  # False: q8 = 0
        "p_A": np.asarray(raw["p_A"], float)[:, 1] if "p_A" in raw else None,  # bar, boom
        "truck": np.asarray(raw["q"], float)[:, truck].mean(axis=0) if len(truck) == 2 else None,
    }


def build(options, payload_kg, sprung=False):
    """Build MuJoCo + C3 (or `--plant hyd`) as wire_chain does, payload on the mount.

    sprung: springs.py's hinges, plant.springs (world.py builds its own and leaves this off).
    """
    scenery = mujoco_plant.with_scenery
    if sprung:
        mujoco_plant.with_scenery = springs.scenery
    try:
        plant = MujocoPlant(
            harness.tune_planner.plan_example.description(), options.timestep
        )
    finally:
        mujoco_plant.with_scenery = scenery
    if sprung:
        plant.springs = springs.Springs(plant)  # before the payload: own weight only, as world
    mass = payload_kg if options.payload_mass is None else options.payload_mass
    com = PAYLOAD_COM if options.payload_com is None else options.payload_com
    box = PAYLOAD_BOX if options.payload_box is None else options.payload_box
    carry_payload(plant, mass, np.asarray(com, float), box)
    fit, damping = perturb_fit(
        k=options.k_scale, d=options.d_scale, lag_shift_s=options.lag_shift
    )
    if options.plant == "hyd":
        damping = np.asarray(damping) * hyd_plant.damping_scale()
    plant.scale_planned_damping(damping)
    passive.apply(plant, options)
    return plant, fit, mass


def seat(plant, q):
    """world._seed on a sprung plant: springs settled at q, then the hang, twice; settled again."""
    q = np.array(q, float)
    for _ in range(2):
        plant.set_state(q)
        plant.springs.settle()
        q[PASSIVE] = passive.hang(plant, q)
    plant.set_state(q)
    plant.springs.settle()
    return q


def replay(segment, options):
    """Play u open loop, ZOH per recorded sample; returns simulated q, dq at t."""
    plant, fit, mass = build(options, segment["payload"])
    t, q, dq = segment["t"], segment["q"], segment["dq"]
    u = np.where(segment["active"][:, None], segment["u"], 0.0)
    passive.tilt(plant, segment, options)
    q0, segment["hang_offset"] = passive.start(plant, segment, options)
    chain = harness.Chain(plant, q[0, TOOL_INDEX], actuation.chain_options(options), fit=fit)
    chain.actuator = actuation.wrap(chain.actuator, options, plant.model.opt.timestep, plant=plant)
    plant.set_state(q0, dq[0])  # passive pair: recorded swing about the model's hang
    chain.actuator.reset(
        tau=plant.h_eff, u=dq[0, PLANNED]
    )  # moving start = steady flow
    sim_q, sim_dq = np.empty_like(q), np.empty_like(dq)
    observe = getattr(chain.actuator, "observe", None)  # boom p_A for Psi, chain only
    for i in range(len(t)):
        sim_q[i], sim_dq[i] = plant.q, plant.dq
        if i + 1 < len(t):
            if observe is not None and segment["p_A"] is not None:
                observe(segment["p_A"][i])
            plant.drive(chain.actuator, chain.psi.apply(u[i]), t[i + 1] - t[i])
    wrap = np.zeros(q.shape[1], bool)
    wrap[PLANNED] = plant.continuous_axes  # rotator
    return sim_q, sim_dq, mass, wrap


def quiet_windows(segment):
    """(start, stop) index pairs where the recorded planned joints are still, before contact."""
    t = segment["t"]
    pad = max(1, int(round(0.3 / np.median(np.diff(t)))))
    window = np.ones(2 * pad + 1)
    speed = np.column_stack([np.convolve(np.abs(v), window / window.size, "same")
                             for v in segment["dq"][:, PLANNED].T])  # 0.6 s mean |dq|
    moving = np.convolve(speed.max(axis=1) > STILL, window, "same") > 0  # +-0.3 s margin
    contact = [v[0] for k, v in segment["events"].items()
               if k in ("t_last_descent", "t_load_off") and v]
    quiet = ~moving & (t < min(contact, default=np.inf))
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if t[b - 1] - t[a] >= QUIET_S]


def damped_fit(t, x):
    """x = c0 + c1 tau + exp(-zeta wn tau) (a cos wd tau + b sin wd tau), tau from window start.

    Trend linear (hang follows the pose); period and zeta by grid + refine, rest linear.
    """
    from scipy.optimize import least_squares

    tau = t - t[0]

    def solve(p):
        period, zeta = p
        wd = 2.0 * np.pi / period
        env = np.exp(-zeta * wd / np.sqrt(1.0 - zeta**2) * tau)
        basis = np.column_stack(
            [np.ones_like(tau), tau, env * np.cos(wd * tau), env * np.sin(wd * tau)]
        )
        c = np.linalg.lstsq(basis, x, rcond=None)[0]
        return c, x - basis @ c

    grid = [(p, z) for p in np.arange(*PERIOD_S, 0.02) for z in np.arange(*ZETA, 0.01)]
    start = min(grid, key=lambda p: np.sum(solve(p)[1] ** 2))
    best = least_squares(lambda p: solve(p)[1], start, bounds=tuple(zip(PERIOD_S, ZETA)))
    (period, zeta), (c0, c1, a, b) = best.x, solve(best.x)[0]
    detrended = x - c0 - c1 * tau
    r2 = 1.0 - np.sum(best.fun**2) / max(np.sum(detrended**2), 1e-18)
    amplitude = float(np.hypot(a, b))
    at_bound = np.any(np.isclose(period, PERIOD_S, rtol=0.01)) or np.any(
        np.isclose(zeta, ZETA, atol=0.005))  # drift or creep, not a swing
    valid = amplitude >= SWAY_FLOOR and r2 >= 0.5 and not at_bound
    return {
        "amplitude": amplitude,  # rad at window start
        "period_s": float(period) if valid else None,
        "zeta": float(zeta) if valid else None,
        "decay_per_period": float(np.exp(-2.0 * np.pi * zeta / np.sqrt(1.0 - zeta**2)))
        if valid else None,
        "hang": float(c0 + c1 * tau[-1] / 2.0),  # mean trend = quasi-static offset
        "r2": float(r2),
    }


def sway(segment, sim_q, load):
    """Per passive joint: damped sinusoid fit per quiet window, recorded and simulated.

    hang_model: passive equilibrium at the recorded window pose (static hang without the
    actuated tracking error). Top level recorded/simulated: the largest recorded swing.
    """
    from crane_model.conventions import ACTUATED_INDICES, Tool
    from crane_model.model import CraneModel, Payload

    t, q = segment["t"], segment["q"]
    model = CraneModel(harness.description_xml(), Tool.PZS100) if load else None
    out = {label: {"windows": []} for label in RING_AXES[len(PLANNED):]}
    for a, b in quiet_windows(segment):
        b = min(b, a + int(np.searchsorted(t[a:b] - t[a], FIT_S)))
        step = max(1, int(round(FIT_DT / np.median(np.diff(t)))))
        rows = slice(a, b, step)
        equilibrium = [None] * len(PASSIVE)
        if model is not None:
            pose = q[a:b, list(ACTUATED_INDICES)].mean(axis=0)
            equilibrium = model.passive_equilibrium(pose, Payload(load[0], load[1], valid=True))
        for k, (label, i) in enumerate(zip(RING_AXES[len(PLANNED):], PASSIVE)):
            out[label]["windows"].append({
                "t0": float(t[a]),
                "t1": float(t[b - 1]),
                "recorded": damped_fit(t[rows], q[rows, i]),
                "simulated": damped_fit(t[rows], sim_q[rows, i]),
                "hang_model": None if equilibrium[k] is None else float(equilibrium[k]),
            })
    for row in out.values():
        if row["windows"]:
            top = max(row["windows"], key=lambda w: w["recorded"]["amplitude"])
            row.update(recorded=top["recorded"], simulated=top["simulated"])
    return out


def score(segment, sim_q, sim_dq, wrap, load=None):
    """Per-joint errors sim - recorded; slew at events; passive pair sway both sides.

    load: (kg, com in K8) for the static hang reference; None skips it.
    """
    t, q, dq = segment["t"], segment["q"], segment["dq"]
    error = sim_q - q
    error[:, wrap] = (error[:, wrap] + np.pi) % (2.0 * np.pi) - np.pi
    rate_error = sim_dq - dq
    joints = {}
    for label, i in zip(RING_AXES, SCORED):
        joints[label] = {
            "rms_q": float(np.sqrt(np.mean(error[:, i] ** 2))),
            "rms_dq": float(np.sqrt(np.mean(rate_error[:, i] ** 2))),
            "final_q": float(error[-1, i]),
        }
    slew_events = {
        name: [float(np.interp(at, t, error[:, SLEW])) for at in times]
        for name, times in segment["events"].items()
    }
    return {"joints": joints, "slew_event_error": slew_events,
            "sway": sway(segment, sim_q, load)}


def plot(path, segment, sim_q, sim_dq):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = segment["t"]
    applied = np.where(segment["active"][:, None], segment["u"], 0.0)
    figure, axes = plt.subplots(len(SCORED), 2, sharex=True, figsize=(12, 14))
    for row, (label, i) in enumerate(zip(RING_AXES, SCORED)):
        for col, (rec, sim, unit) in enumerate(
            ((segment["q"], sim_q, "q"), (segment["dq"], sim_dq, "dq"))
        ):
            axes[row, col].plot(t, rec[:, i], "k", lw=1, label="recorded")
            axes[row, col].plot(t, sim[:, i], "C1", lw=1, label="sim")
            axes[row, col].set_ylabel(f"{label} {unit}")
        if i in PLANNED:
            axes[row, 1].plot(t, applied[:, PLANNED.index(i)], "C0", lw=0.6, label="u")
    for name, times in segment["events"].items():
        for at in times:
            for ax in axes.flat:
                ax.axvline(at, color="0.6", lw=0.6)
    axes[0, 1].legend(loc="upper right", fontsize=7)
    axes[-1, 0].set_xlabel("t, s")
    axes[-1, 1].set_xlabel("t, s")
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("segment", type=Path)
    parser.add_argument("--json", type=Path, help="scores; default SEGMENT.replay.json")
    parser.add_argument("--plot", type=Path, nargs="?", const=True, default=None)
    parser.add_argument("--save", type=Path, help="npz of t, q, dq, sim_q, sim_dq, u")
    harness.add_arguments(parser)
    actuation.add_arguments(parser)
    passive.add_arguments(parser)
    parser.set_defaults(
        payload_mass=None, payload_com=None
    )  # None: npz payload, 880 kg block
    options = parser.parse_args(argv)
    segment = load_segment(options.segment)
    start = time.perf_counter()
    sim_q, sim_dq, mass, wrap = replay(segment, options)
    wall = time.perf_counter() - start
    com = PAYLOAD_COM if options.payload_com is None else options.payload_com
    load = (mass, np.asarray(com, float)) if mass else None
    result = score(segment, sim_q, sim_dq, wrap, load=load)
    result.update(
        segment=str(options.segment),
        duration_s=float(segment["t"][-1] - segment["t"][0]),
        wall_s=wall,
        payload_kg=mass,
        hang_offset=np.asarray(segment["hang_offset"]).tolist(),  # rad, recorded - model
        plant=options.plant,
        options={
            k: getattr(options, k)
            for k in (
                "k_scale",
                "d_scale",
                "dead_time",
                "lag_shift",
                "psi_gain_positive",
                "psi_gain_negative",
                "hyd_k_scale",
                "hyd_spool_open",
                "timestep",
                "payload_com",
                "payload_box",
                "act_map",
                "act_delay",
                "act_stick",
                "act_params",
                "act_chain",
                "chain_axes",
                "chain_psi",
                "chain_psi_step",
                "chain_deadband",
                "chain_hyst",
                "chain_floor",
                "chain_band",
                "chain_compliance",
                "chain_backlash",
                "chain_creep",
                "passive_friction",
                "passive_damping",
                "passive_armature",
                "start_hang",
                "truck_tilt",
            )
        },
    )
    if options.save:
        np.savez(options.save, t=segment["t"], q=segment["q"], dq=segment["dq"],
                 sim_q=sim_q, sim_dq=sim_dq, u=segment["u"], active=segment["active"])
    out = options.json or options.segment.with_suffix(".replay.json")
    out.write_text(json.dumps(result, indent=1))
    for label, row in result["joints"].items():
        print(
            f"{label:5s} rms_q {row['rms_q']:.4f}  rms_dq {row['rms_dq']:.4f}  "
            f"final {row['final_q']:+.4f}"
        )
    print(f"{result['duration_s']:.1f} s replayed in {wall:.1f} s -> {out}")
    if options.plot:
        path = (
            options.segment.with_suffix(".replay.png")
            if options.plot is True
            else options.plot
        )
        plot(path, segment, sim_q, sim_dq)
        print(f"plot -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
