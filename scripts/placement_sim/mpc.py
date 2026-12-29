"""
--change mpc-transfer: crane_mpc's own `Cycle` drives the loaded transfer, closed over the wire as wire_chain's `fly` does.

As the crane with `a2b_mpc_drives`: the planner's plan and curve, the payload the tree tells (`SetMpcPayload`: 880 kg box,
place read at the pickup), horizons to the JTC until WaitForMoveComplete lets the move go, then controller off.
Solver failure, escalation, silence: `Cycle`; no horizon for 0.24 s: the JTC holds. Settings: `--set`, `--ocp-fit` (harness).
"""

from collections import deque

import harness
import numpy as np
from actuation import stream
from crane_mpc import cycle as cy
from crane_mpc import horizon as hz
from crane_mpc.equilibrium import Equilibrium
from crane_mpc.solver import Outcome
from crane_model.model import Payload
from harness import ACTUATED, PASSIVE, PLANNED, cs
from wire_chain import DIVERGED_SWAY, TOPIC_TIMEOUT, Playback, stamp_of

SILENT_S = 41 * 0.12  # s without a horizon that fail the move, WaitForMoveComplete kHorizonMaxAge
NAMES = [f"j{i}" for i in range(cs.GENERALIZED_DOF)]


class Sway:
    """Tip and tilt as /joint_states has them; 18 Nov at rest (measured_base/mpc/noise.py), delay: boom_two/out/clock.txt."""

    Q_SD = 0.06e-3  # rad
    DQ_SD = np.array([4.0e-3, 3.1e-3])  # rad/s
    BIAS = np.array([4.3e-3, -3.7e-3])  # rad/s, gyros' zero, the hardware does not take it out
    DELAY = 4  # ticks of 10 ms

    def __init__(self, rng, scale):
        self.rng, self.scale = rng, scale

    def start(self, q, dq):
        self.past, self.k = deque([(q, dq)] * (self.DELAY + 1), maxlen=self.DELAY + 1), 0
        self.tick(q, dq)

    def tick(self, q, dq):
        self.past.append((q, dq))
        if self.k % 3 != 2:  # new values on two of three ticks
            (q, dq), n = self.past[0], self.rng.standard_normal((2, 2))
            self.q = q + self.scale * self.Q_SD * n[0]
            self.dq = dq + self.scale * (self.BIAS + self.DQ_SD * n[1])
        self.k += 1


class Mpc:
    def __init__(self, options, moves):
        import changes

        v, self.moves, self.on = changes.values(options), moves, False
        fit = harness.ocp_fit(options.ocp_fit, options.set)
        self.p, hydraulics = harness.settings(options.set, fit)
        self.ocp = harness.create_solver(self.p, hydraulics, actuator_fit=fit)
        self.ocp.solve_budget_s = 10.0  # wall time here is not the crane's
        self.latency = v["wire_s"]
        self.sway = Sway(stream(options.seed, f"sway {options.plan}"), v["sway_noise"])
        p = self.p
        self.bounds = cy.Bounds(
            float(p["max_clock_skew"]), float(p["max_reference_age_loaded"]), float(p["max_state_age"]),
            int(p["max_consecutive_failures"]), float(p["min_progress_rate"]), float(p["max_stall_time"]),
        )

    def start(self, w, com):
        """The plan last made by `moves` runs from now; com: load as told by the tree, m in K8."""
        plan, load, h = self.moves.plan, self.moves.payload, w.chain.step_s
        load = Payload(load.mass_kg, np.asarray(com, float), load.inertia_k8_kg_m2, True)
        self.timing = cy.Timing(self.p["Ts"], self.p["sensor_to_valve_delay"], jtc_period=h)
        self.cycle = c = cy.Cycle(self.timing, hz.Grid(self.timing.Ts, int(self.p["horizon_length"])), "active")
        self.ocp.set_payload(load.mass_kg, load.center_of_mass_k8_m, load.inertia_k8_kg_m2)
        c.ocp, c.equilibrium = self.ocp, Equilibrium(self.moves.model, load)
        now = self.ns(w.t)
        reference = hz.Knots.zeros(len(plan.time))
        reference.t[:], reference.q_a_ref[:], reference.dq_a_ref[:] = plan.time, plan.q_a, plan.dq_a
        c.adopt_reference(reference, now)
        if np.all(np.diff(plan.timing.s) >= 0.0):  # else refused, silent: horizon.path_from_message
            c.adopt_path(harness.path_control(plan), plan.duration, now, plan.timing.s)
        self.every, self.k, self.flight = int(round(self.timing.Ts / h)), 0, []
        self.live, self.receipt, self.sent = Playback.hold(w.t, w.feedback()[0]), w.t, w.t
        self.count = dict.fromkeys(("solves", "failed", "unpublished", "silent", "held", "stalled", "diverged"), 0)
        self.sway.start(w.q[PASSIVE], w.plant.dq[PASSIVE])
        self.on = True

    @staticmethod
    def ns(t):
        return int(round(t * 1e9))

    def update(self, w, q, dq):
        """One JTC tick, before its law; returns what it samples. q, dq: planned joints as the JTC reads them."""
        if self.k:
            self.sway.tick(w.q[PASSIVE], w.plant.dq[PASSIVE])
        if self.k % self.every == 0:
            self.solve(w, q, dq)
        self.k += 1
        while self.flight and self.flight[0][0] <= w.t + 1e-9:
            self.live, self.receipt = Playback(self.flight.pop(0)[1], w.t, q, dq), w.t
        if w.t - self.receipt > TOPIC_TIMEOUT:
            self.live, self.receipt = Playback.hold(w.t, q), np.inf
            self.count["held"] += 1
        return self.live

    def record(self, w, u):
        self.timing.record_output(self.ns(w.t), u)

    def solve(self, w, q, dq):
        c, n, now = self.cycle, self.count, self.ns(w.t)
        x, v = w.q, w.plant.dq
        x[PLANNED], v[PLANNED] = q, dq
        c.begin()
        step = c.step(
            now, now, cy.Measurement(x[ACTUATED], v[ACTUATED], self.sway.q, self.sway.dq, 0.0, 0.0),
            self.bounds, publish=lambda: self.send(w.t),
        )
        n["silent"] += step.silence is not None
        if step.silence is None:
            n["solves"] += 1
            n["failed"] += step.solution is None or step.solution.outcome is not Outcome.CONVERGED
            n["unpublished"] += step.verdict is None or not step.verdict.published
            n["stalled"] += c.progress_stalled
        hang = c.equilibrium.table(x[ACTUATED], x[None, PLANNED])[0]
        n["diverged"] = int(n["diverged"] or not np.abs(w.plant.q[PASSIVE] - hang).max() <= DIVERGED_SWAY)

    def send(self, t):
        """node.publish_horizon."""
        c, d = self.cycle, self.timing
        message = hz.horizon_to_message(
            c.horizon, NAMES, stamp_of(d.stamp_ns() / 1e9), lead=d.delay, period=d.jtc_period,
            in_flight=c.last_horizon, in_flight_u=c.in_flight_command(), linear=c.command_state,
        )
        self.flight.append((t + self.latency, hz.truncated(message, float(self.p["horizon_publish_s"]))))
        self.sent = t

    def stopped(self, t):
        """Why the move is lost, or ''. Divergence: no rule on the crane but the operator's; wire_chain's bound."""
        if self.count["diverged"]:
            return "mpc diverged"
        return "mpc silent" if t - self.sent > SILENT_S else ""


def transfers(ev, log, columns, model, mass):
    """Side file, with or without the MPC: one dict and one log per transfer flown. Sway: true, off the hang of the true load, less its mean over the last 2.7 s."""
    rows, tracks, L = [], [], np.asarray(log)
    t = L[:, columns["t"]]
    for m in ev.get("transfers", []):
        r = L[(t > m["t0"]) & (t <= m["t1"] + 1e-9)]
        q, dq, s = r[:, columns["q"]], np.abs(r[:, columns["dq_u"]]), r[:, columns["t"]]
        x = q[:, PASSIVE] - Equilibrium(model, Payload(mass, m["com"], np.zeros((3, 3)), True)).table(q[0, ACTUATED], q[:, PLANNED])
        x = x - x[s > m["t1"] - 2.7].mean(axis=0)
        end, after = np.searchsorted(s, m["end"] - 1e-9), (s >= m["end"]) & (s < m["end"] + 2.7)
        rows.append({
            "t_plan_end_s": m["end"] - m["t0"], "t_settle_s": m["t1"] - m["end"], "settled": m["settled"],
            "rate_end": dq[min(end, len(dq) - 1)].tolist(), "rate_after": dq[after].max(axis=0).tolist() if after.any() else None,
            "sway_peak": np.abs(x).max(axis=0).tolist(), "rate_peak": dq.max(axis=0).tolist(),
            "why": m["why"], "mpc": m.get("mpc"), "law": np.asarray(m["law"]).tolist(),
        })
        tracks.append(np.c_[r, x])
    return rows, tracks
