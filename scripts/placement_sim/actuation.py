"""
Measured actuator layer between the JTC output `u` and C3 (issue 363 step 0/1).

    u -> static map -> per-axis dead time -> stiction -> C3 (or `--plant hyd`)

Each element is off unless its flag is given; the flag's value scales it:
`--act-map S` (gain deviation from 1 x S), `--act-delay S` (dead times x S),
`--act-stick S` (breakaway thresholds x S). `--act-params FILE` overrides the
tables below by key. The map replaces PsiGain and the delay replaces C3's own
dead time while on. All in u-space: the layer reads only the command stream.

Breakaway: a stuck axis delivers 0 and integrates the delayed command since it
stuck; it breaks free once that sum passes the per-direction threshold, and
sticks again when the command falls below the release speed or reverses. Open
loop that sum is the analogue of the JTC error the PI winds into `u` during a
stall (11-18 -theta1: signed int u from stop to onset p50 1.6 mrad,
`slew_target.md` 1.2 for the error itself).
"""

import copy
import json

import numpy as np

AXES = ("sw", "ha", "ka", "sa", "ro")
#: |u| rad/s (m/s telescope) at the static-map bin centres
MAP_SPEED = (0.0035, 0.0075, 0.0125, 0.02, 0.0325, 0.05, 0.075, 0.11, 0.165, 0.25, 0.65)
DEFAULTS = {
    # delivered/commanded, recorded over replayed C3; ha and ro+ x1.1 from 25 mrad/s (hi sweep)
    "map_positive": {
        "sw": (1.25, 0.86, 1.04, 0.85, 0.88, 0.93, 0.97, 0.97, 0.96, 1.00, 1.00),
        "ha": (0.27, 0.51, 0.58, 0.87, 1.13, 1.09, 1.13, 1.13, 1.13, 1.13, 1.13),
        "ka": (0.44, 0.77, 0.77, 0.88, 0.96, 1.15, 1.27, 1.27, 1.27, 1.27, 1.27),
        "sa": (3.00, 2.96, 2.15, 1.47, 1.11, 1.06, 0.94, 0.94, 0.94, 0.94, 0.94),
        "ro": (0.00, 0.20, 0.41, 0.91, 1.51, 1.46, 2.04, 1.91, 1.50, 1.32, 1.14),
    },
    "map_negative": {
        "sw": (0.36, 0.39, 0.69, 1.00, 0.99, 0.97, 0.96, 0.95, 0.99, 0.98, 0.95),
        "ha": (1.88, 0.72, 1.10, 1.09, 1.29, 1.21, 1.10, 1.10, 1.10, 1.10, 1.10),
        "ka": (1.97, 1.25, 1.12, 0.98, 1.00, 1.14, 1.39, 1.31, 1.19, 1.19, 1.19),
        "sa": (0.45, 0.49, 0.71, 1.09, 0.91, 0.93, 1.00, 1.03, 1.03, 1.03, 1.03),
        "ro": (2.43, 1.44, 1.26, 1.25, 0.98, 1.24, 1.55, 1.50, 1.26, 1.09, 1.09),
    },
    "map_scale": {"sw": 1.0, "ha": 1.0, "ka": 1.0, "sa": 1.0, "ro": 1.0},
    "dead_time_s": {"sw": 0.15, "ha": 0.09, "ka": 0.06, "sa": 0.18, "ro": 0.12},
    # signed int u since sticking, rad (m); null: axis never sticks
    "breakaway_positive": {"sw": 0.0, "sa": 0.0, "ro": 0.0115},
    "breakaway_negative": {"sw": 0.0016, "sa": 0.0097, "ro": 0.0},
    "release": {"sw": 0.0005, "sa": 0.0005, "ro": 0.0005},  # |u| rad/s (m/s) below which it sticks
}


def add_arguments(parser) -> None:
    group = parser.add_argument_group("measured actuation (off unless given; value = scale)")
    for name, what in (("map", "static map |u| -> delivered, replaces Psi gain"),
                       ("delay", "per-axis dead time, replaces --dead-time"),
                       ("stick", "breakaway thresholds")):
        group.add_argument(f"--act-{name}", type=float, nargs="?", const=1.0, default=None,
                           metavar="SCALE", help=what)
    group.add_argument("--act-params", default=None, metavar="JSON",
                       help="file or inline json overriding the tables by key")


def parameters(options) -> dict:
    params = copy.deepcopy(DEFAULTS)
    source = getattr(options, "act_params", None)
    if source:
        text = source if source.lstrip().startswith("{") else open(source).read()
        for key, value in json.loads(text).items():
            params[key].update(value)
    return params


def active(options) -> bool:
    return any(getattr(options, f"act_{n}", None) is not None for n in ("map", "delay", "stick"))


def chain_options(options):
    """Options for `harness.Chain`: no Psi gain under the map, no C3 dead time under the delay."""
    out = copy.copy(options)
    if getattr(options, "act_map", None) is not None:
        out.psi_gain_positive = out.psi_gain_negative = None
    if getattr(options, "act_delay", None) is not None:
        out.dead_time = 0.0
    return out


def wrap(actuator, options, timestep):
    """`actuator` itself when every element is off, so the plant is bit-identical."""
    return Actuation(actuator, options, timestep) if active(options) else actuator


class Actuation:
    def __init__(self, inner, options, timestep) -> None:
        self.inner, self.dt = inner, float(timestep)
        p = parameters(options)
        self.map_on = options.act_map is not None
        if self.map_on:
            scale = options.act_map * np.array([p["map_scale"][a] for a in AXES])
            self.gain = {
                side: 1.0 + scale[:, None]
                * (np.array([p[f"map_{side}"][a] for a in AXES], float) - 1.0)
                for side in ("positive", "negative")
            }
        delay = np.zeros(len(AXES))
        if options.act_delay is not None:
            delay = options.act_delay * np.array([p["dead_time_s"][a] for a in AXES])
        self.n_delay = np.round(delay / self.dt).astype(int)
        nan = float("nan")
        stick = options.act_stick
        self.sticks = np.array([stick is not None and a in p["release"] for a in AXES])
        s = 0.0 if stick is None else stick
        self.th_pos = s * np.array([p["breakaway_positive"].get(a) or 0.0 for a in AXES])
        self.th_neg = s * np.array([p["breakaway_negative"].get(a) or 0.0 for a in AXES])
        self.release = np.array([p["release"].get(a, nan) for a in AXES])
        self.reset()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self, tau=None, u=None) -> None:
        self.inner.reset(tau, u)
        u0 = np.zeros(len(AXES)) if u is None else np.asarray(u, float).reshape(len(AXES))
        self.history = np.tile(u0, (int(self.n_delay.max()) + 1, 1))  # moving start = steady
        self.head = 0
        self.moving = np.where(self.sticks, np.sign(u0) * (np.abs(u0) >= self.release), 0.0)
        self.integral = np.zeros(len(AXES))
        self._last = None

    def shape(self, u) -> np.ndarray:
        if not self.map_on:
            return u
        if self._last is not None and np.array_equal(u, self._last[0]):
            return self._last[1]  # u is held over the control tick
        gain = np.empty(len(AXES))
        for i in range(len(AXES)):
            table = self.gain["positive" if u[i] >= 0.0 else "negative"][i]
            gain[i] = np.interp(abs(u[i]), MAP_SPEED, table)
        self._last = (u.copy(), gain * u)
        return self._last[1]

    def delay(self, u) -> np.ndarray:
        size = len(self.history)
        self.head = (self.head + 1) % size
        self.history[self.head] = u
        return self.history[(self.head - self.n_delay) % size, np.arange(len(AXES))]

    def stick(self, u) -> np.ndarray:
        out = u.copy()
        for i in np.flatnonzero(self.sticks):
            if self.moving[i] and (abs(u[i]) < self.release[i] or np.sign(u[i]) != self.moving[i]):
                self.moving[i], self.integral[i] = 0.0, 0.0
            if not self.moving[i]:
                self.integral[i] += u[i] * self.dt
                if self.integral[i] > self.th_pos[i] and u[i] > 0.0:
                    self.moving[i] = 1.0
                elif self.integral[i] < -self.th_neg[i] and u[i] < 0.0:
                    self.moving[i] = -1.0
                else:
                    out[i] = 0.0
        return out

    def step(self, u, dq) -> np.ndarray:
        command = self.stick(self.delay(self.shape(np.asarray(u, float).reshape(len(AXES)))))
        return self.inner.step(command, dq)
