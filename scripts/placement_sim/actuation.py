"""
Measured actuator layer between the JTC output `u` and C3 (issue 363 step 0/1).

    u -> static map -> per-axis dead time -> stiction -> C3 (or `--plant hyd`)

Empirical (94003ca), each element off unless its flag is given; the flag's value scales it:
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

Chain (`--act-chain S`, exclusive with the above): the physical command chain

    u -> Psi (deployed table) -> sp, dead time -> H (sp -> joint velocity) -> lag -> C3

H is the measured static valve curve (`records/analysis_2026-11-18/replay/hydraulics_H/
curve.csv`, 11-16 + 11-18 pooled, campaign above, isotonic), x S. C3 runs without Psi gain and
dead time. Study knobs in hydraulic terms: `--chain-psi` table, `--chain-psi-step` (step at
u = 0+ set to S x the edge of the valve simulated, i.e. x the deadband scale), `--chain-deadband`
(H edges x S, continuous: db 0 opens from v = 0), both `S` or per direction `S+,S-`; H gains
via `--act-params` `chain_gain`. Dynamic elements (`records/analysis_2026-11-18/friction/`), off
unless given, value = scale:
`--chain-hyst`: spool edge hysteresis; with |sp| falling H reads up to `chain_hyst` further open,
reset when sp changes sign; `S` or per direction `S+,S-`.
`--chain-floor`: flow at the spool edge the static bins miss (stuck column there reads v = 0):
H >= v from sp up; boom lowering delivers ~3.5 mrad/s at any opening.
`--chain-band`: Coulomb band x oil compliance = lost motion. The H flow first compresses oil
until the pressure crosses the band (breakaway = running pressure), then moves the joint; a
reversal crosses the whole band. Closed valve: pressure relaxes to rest. `--chain-compliance S`
scales the compliance. `--chain-backlash`: rotator gear play, total travel.
`--chain-creep`: empirical +theta1 slew creep while the boom lowers and |u_sw| < EDGE_V, rate
drawn once per actuator build (= per placement in run_wall) from N(mean, sd), x S; cause unknown.
On the delivered command of whatever drives the slew (chain, --act-* layer or plain C3).
`--act-axes`: the axes the --act-* layer drives; an axis neither it nor the chain drives is C3 as
fitted, its dead time kept.
`--chain-step-flow`: H at the Psi step level set to the flow measured there once the pressure has
built up (`chain_step_flow`; slew +: 2.69 mrad/s, 18 Nov outside the set-downs). The pooled table
holds a median over the build-up there, which the band then counts again.
`--act-psi-key`: the --act-map tables (fitted behind Psi_1118) read at the 11-18 command that gives
the day's setpoint, u -> Psi_1118^-1(Psi_day(u)), on the axes whose Psi differs (slew, telescope).
`map_edge` (`--act-params`): per axis (+, -) the |u| below which the map delivers 0.
`chain_hyst_top`: sp above which the chain has no hysteresis. `chain_dead_open`: axes whose dead
time delays opening only (|sp| rising); closing is not delayed. `--boom-i`: the JTC boom integral
gain (run_wall).
`--slew-ring`: slewing-ring Coulomb friction on the slew joint, MuJoCo `frictionloss` set before
every plant step: half width f0 + f1 x the boom's C3 force, N m (`ring` sw: f0, f1; the boom force
stands in for the tipping moment); stiff (2 steps, impedance 0.9999), so it holds the tilt torque
without creep. A joint torque: the chain's slew lost motion goes off with it (`chain_band` sw 0),
C3's force state builds against it.
`--slew-hold F`: the slew joint stands on Coulomb friction (half width F, N m) while the chain's
delayed slew setpoint is 0; C3's slew force restarts from the plant's hold force when it opens.
`--valve-hold S S S S S`: C3's k x S per axis while its setpoint behind the dead time is 0; a rate
law, so the force carries over at both ends.
`--slew-one FILE`: the slew as one model in place of its chain and C3 (`--act-chain` tables, lost
motion, hysteresis, creep, step flow, `--hold-k-scale` have no effect on it); class SlewOne.
`--telescope-lost-motion FILE`: the telescope's map as measured under way, and after a reversal it
stands until `pull_in_m` / `push_out_m` of delivered travel are taken up, kept while it stands; in
place of its table (which held the standing time as well), one-sided breakaway and release. With
`valve` in the file its dead time is the valve driver's, as SlewOne's: shut `shut_s` after the
command leaves a side, open once it kept the other for `open_s` more.
`--act-descent`: boom lowering with a block in the jaws (`observe_load`, run_wall only) in place of
the load-blind map row, and a boom lag; `descent`, attribution/descent. The in-air law holds while
the block lands: the field's landing rate is a closed-loop reading the rigid contact here stalls on.
"""

import argparse
import copy
import json

import numpy as np
import psi

AXES = ("sw", "ha", "ka", "sa", "ro")
HA, TELE = 1, 3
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
    "map_edge": {},  # axis: (+, -) |u| below which the map is 0, linear to its first bin; null as is
}
CHAIN = {
    # H x1e3: |sp| -> |v| rad/s (m/s telescope), per axis and direction
    "sw+": ((0, 0.6442, 1.397, 2.403, 4.16, 5.796, 7.819, 10.62, 13.73, 17.87, 24.16, 27.87, 48.79,
            68.12, 92.14, 131.9, 200.5, 349.6, 592.8),
            (0, 0.3533, 0.4811, 0.4811, 0.504, 0.504, 1.2, 1.325, 1.325, 5.067, 13.94, 15.34, 41.15,
            60.56, 77.63, 106.6, 164.7, 295.6, 498.8)),
    "sw-": ((0, 0.7496, 1.524, 2.573, 4.008, 6.864, 7.349, 9.753, 12.57, 16.5, 25, 31.08, 46.09,
            65.04, 96.99, 133.3, 191.2, 357.3, 597.1),
            (0, 0.1051, 0.1051, 0.1051, 0.1051, 0.1051, 0.2296, 0.3806, 1.217, 9.873, 20.71, 31.98,
            43.89, 61.12, 81.82, 118.5, 165.9, 314.5, 526.6)),
    "ha+": ((0, 6.32, 8.104, 11.5, 15.78, 28, 35.15, 47.21, 61.47, 83.73, 135.8, 173.3, 265.1,
            370.7, 671.6, 950.5),
            (0, 0.7724, 1.481, 2.794, 11.25, 15.85, 19.03, 22.16, 27.05, 31.16, 39.77, 47.68, 71.06,
            93.3, 182.4, 254.6)),
    "ha-": ((0, 1.235, 2.575, 5.226, 12.54, 16.69, 19.94, 27.48, 33.74, 45.72, 56.65, 80.59, 106.1,
            159.1, 216.7, 386.1, 600, 912.2),
            (0, 3.514, 3.514, 27.33, 35.78, 42.99, 51.2, 51.98, 51.98, 51.98, 51.98, 63.18, 72.8,
            92.03, 108, 141.4, 189.1, 281.3)),
    "ka+": ((0, 30.29, 42.21, 61.38, 79.97, 100.7, 133.5, 169.4, 220, 291.4, 428.7, 577.5, 925.6),
            (0, 1.463, 2.419, 3.769, 6.138, 8.63, 13.43, 16.87, 24.19, 31.69, 59.05, 106.1, 272.6)),
    "ka-": ((0, 140.7, 182.5, 228.7, 314.1, 439.2, 621, 897.2),
            (0, 15.43, 19.74, 26.53, 33.33, 49.77, 118.8, 263.6)),
    "sa+": ((0, 0.6741, 1.065, 3.257, 5.329, 8.327, 10.85, 12.22, 17.46, 22.83, 29.13, 45.02, 68.4,
            90.63, 129.3, 212.3, 281.3, 552.4),
            (0, 0, 0, 0, 0, 11.04, 17.39, 18.85, 22.84, 23.51, 25.36, 37.88, 43.09, 48.68, 65.26,
            85.6, 112.5, 239.8)),
    "sa-": ((0, 0.7256, 1.703, 2.518, 4.119, 5.964, 8.383, 12.75, 18.54, 22.43, 27.35, 44.31, 61.11,
            80.25, 108.2, 183.6, 324.7, 541.2),
            (0, 0, 0.04826, 15.22, 24.9, 28.49, 33.94, 43.31, 49.93, 54.74, 58.86, 85.45, 99.79,
            112.2, 129.1, 169, 214.8, 317.7)),
    "ro+": ((0, 3.312, 4.261, 5.753, 7.88, 10.31, 12.55, 16.47, 21.33, 31.28, 39.34, 59.92, 83.38,
            114.6, 195.8, 267.6, 535.1),
            (0, 0.02937, 0.02937, 0.1591, 0.1591, 0.2387, 0.2387, 0.2387, 54.45, 72.01, 75.77, 177,
            226.9, 310.1, 552.2, 754.5, 1607)),
    "ro-": ((0, 3.406, 4.046, 8.145, 10.94, 13.08, 18.83, 21.96, 32, 43.34, 60.38, 91.52, 109.3,
            174.2, 271.5, 543),
            (0, 0, 0.3532, 3.034, 37.66, 37.66, 37.66, 83.78, 83.78, 134.3, 193.4, 269.9, 346.6,
            549.3, 831.3, 1667)),
    "chain_gain": {**{a: (1.0, 1.0) for a in AXES}, "ka": (1.05, 1.05)},  # (+, -) x H
    "chain_dead_time_s": {"sw": 0.10, "ha": 0.05, "ka": 0.0, "sa": 0.12, "ro": 0.09},  # on sp
    "chain_lag_s": {"sw": 0.10, "ha": 0.15, "ka": 0.10, "sa": 0.06, "ro": 0.15},  # after H
    "chain_hyst": {"sw": (1.0, 7.0)},  # sp x1e3 (+, -), falling vs rising; 11-18 step-region travel
    "chain_hyst_top": {},  # axis: sp x1e3 above which the reach is |sp| (no hysteresis)
    "chain_dead_open": [],  # axes whose dead time delays opening only; closing follows sp at once
    # (+, -) (sp, v) x1e3; slew - (6.5, 1.5), the -theta1 build-up flow, drifts the replay
    "chain_floor": {"ha": (None, (0.0, 3.5))},
    "chain_band": {"sw": (1654.0, 1183.0), "sa": (10330.0, 10330.0)},  # N m (N) to move +, -
    "chain_compliance": {"sw": (2.69e-6, 5.65e-6), "sa": (0.44e-6, 0.44e-6)},  # rad/N m, m/N
    "chain_relax_s": {"sw": 1.0, "sa": 1.0},  # closed valve: pressure back to rest
    # axis: (c0, c1, f0, f1, p_empty, p_loaded), edges c0 + c1 p_A +- (f0 + f1 p_A), N m, p_A bar
    "chain_band_load": {},  # p_A: replay recorded boom; run_wall p_empty..p_loaded by carried share
    "ring": {},  # sw: (f0 N m, f1 per N m of boom force), --slew-ring; attribution/slew_s3
    "chain_backlash": {"ro": 0.01},  # rad, total
    "chain_creep": {"sw": (2.1e-4, 2.1e-4)},  # rad/s +theta1, (mean, sd over placements)
    "chain_p_A": {"ha": 160.0},  # bar, boom p_A when the segment has none
    "chain_step_flow": {"sw": ((13.73, 2.69), None)},  # (+, -) (sp, v) x1e3; creep/field_rates.py
    "descent": {  # boom lowering, block carried; rad/s; descent/profile_out.txt, gain_out.txt
        "crawl": 0.010,  # |u| below: the two crawl laws
        "slope": 1.1,
        "offset": 0.005,
        "fade": 0.0005,  # |u| the offset comes in over: full at u -0.8 mrad/s in the field; a choice
        "speed": (0.010, 0.020, 0.0325, 0.05, 0.075, 0.11),  # |u| -> gain; 0.11 up: the map's
        "gain": (1.6, 1.33, 1.33, 1.25, 1.25, 1.10),  # 1.6: joins the crawl law, 10-20 has no data
        "lag_s": 0.21,  # dead time and C3 give 0.19 s (step response): 0.40 s in all
    },
}
DEFAULTS.update(CHAIN)
EDGE_V = 0.002  # rad/s (m/s): H deadband edge = sp where H reaches this
NM_BAR = 127.24  # slew torque per bar of a chamber
MOVING_V = 0.0005  # rad/s (m/s): a start faster than this begins at the band edge
_CREEP_RNG = []  # one generator per process, seeded from options.seed


def stream(seed, source):
    """Generator of one random source: switching a source off shifts no other's draws."""
    return np.random.default_rng([seed or 0, *source.encode()])


def add_arguments(parser) -> None:
    group = parser.add_argument_group("measured actuation (off unless given; value = scale)")
    for name, what in (("map", "static map |u| -> delivered, replaces Psi gain"),
                       ("delay", "per-axis dead time, replaces --dead-time"),
                       ("stick", "breakaway thresholds")):
        group.add_argument(f"--act-{name}", type=float, nargs="?", const=1.0, default=None,
                           metavar="SCALE", help=what)
    group.add_argument("--act-params", default=None, metavar="JSON",
                       help="file or inline json overriding the tables by key")
    group.add_argument("--act-chain", type=float, nargs="?", const=1.0, default=None,
                       metavar="SCALE", help="u -> Psi -> H -> C3 instead; value = H gain")
    group.add_argument("--chain-axes", default=None, metavar="AX,AX",
                       help="axes the chain drives, the rest the --act-* layer; default all")
    group.add_argument("--act-axes", default=None, metavar="AX,AX",
                       help="axes the --act-* layer drives; default all; others plain C3")
    group.add_argument("--act-descent", action="store_true",
                       help="boom lowering by carried load (two crawl regimes), boom lag")
    group.add_argument("--chain-step-flow", action="store_true",
                       help="H at the Psi step = the built-up flow measured there")
    group.add_argument("--slew-ring", action="store_true",
                       help="slewing-ring friction on the slew joint (frictionloss), by boom force")
    group.add_argument("--slew-hold", type=float, default=None, metavar="F",
                       help="N m, friction holding the slew joint while its valve is shut")
    group.add_argument("--valve-hold", type=float, nargs=len(AXES), default=None, metavar="S",
                       help="C3 k x S per axis while its valve is shut")
    group.add_argument("--slew-one", default=None, metavar="FILE",
                       help="json: slew by valve driver, two oil chambers, friction by boom force")
    group.add_argument("--telescope-lost-motion", default=None, metavar="FILE",
                       help="json: telescope's speed map and travel taken up at a reversal, in "
                       "place of its --act-map row and --act-stick (telescope_1118.json)")
    group.add_argument("--act-psi-key", action="store_true",
                       help="--act-map on the day's Psi: u -> Psi_1118^-1(Psi_day(u)) on sw, sa")
    group.add_argument("--boom-i", type=float, default=None, metavar="GAIN",
                       help="boom integral gain of the JTC; default velocity_loop.yaml")
    group.add_argument("--chain-psi", choices=("1118", "1116"), default="1118")
    group.add_argument("--chain-psi-step", type=_sides, default=None, metavar="S[,S-]",
                       help="Psi step at u = 0+ = S x the scaled H edge; default deployed")
    group.add_argument("--chain-deadband", type=_sides, default=(1.0, 1.0), metavar="S[,S-]",
                       help="H deadband edges x S, per direction +,-")
    group.add_argument("--chain-compliance", type=float, default=1.0, metavar="SCALE")
    group.add_argument("--chain-hyst", type=_sides, nargs="?", const=(1.0, 1.0), default=None,
                       metavar="S[,S-]", help="spool edge hysteresis, per direction +,-")
    for name, what in (("floor", "edge flow"), ("band", "Coulomb band"),
                       ("backlash", "rotator play"), ("creep", "slew creep while the boom lowers")):
        group.add_argument(f"--chain-{name}", type=float, nargs="?", const=1.0, default=None,
                           metavar="SCALE", help=what)


def _sides(text):
    """'S' or 'S+,S-' -> (S+, S-)."""
    s = [float(x) for x in str(text).split(",")]
    if len(s) not in (1, 2):
        raise argparse.ArgumentTypeError(f"{text!r}: S or S+,S-")
    return (s[0], s[-1])


def parameters(options) -> dict:
    params = copy.deepcopy(DEFAULTS)
    source = getattr(options, "act_params", None)
    if source:
        text = source if source.lstrip().startswith("{") else open(source).read()
        for key, value in json.loads(text).items():
            if isinstance(params[key], dict):
                params[key].update(value)
            else:
                params[key] = value  # an H row: (sp, v) x1e3
    return params


def active(options) -> bool:
    return any(getattr(options, f"act_{n}", None) is not None
               for n in ("map", "delay", "stick", "chain"))


def chain_axes(options, flag="chain_axes") -> np.ndarray:
    """Mask of the axes the chain (flag act_axes: the --act-* layer) drives."""
    names = getattr(options, flag, None)
    names = AXES if names is None else names.split(",")
    if set(names) - set(AXES):
        raise SystemExit(f"--{flag.replace('_', '-')}: unknown {sorted(set(names) - set(AXES))}, "
                         f"known {AXES}")
    return np.isin(AXES, names)


def chain_on(options) -> bool:
    if getattr(options, "act_chain", None) is None:
        return False
    if chain_axes(options).all() and any(
        getattr(options, f"act_{n}", None) is not None for n in ("map", "delay", "stick")
    ):
        raise SystemExit("--act-chain replaces --act-map/--act-delay/--act-stick")
    return True


def chain_options(options):
    """Options for `harness.Chain`: no Psi gain under the map, no C3 dead time under the delay."""
    out = copy.copy(options)
    if chain_on(options):
        out.psi_gain_positive = out.psi_gain_negative = None
        out.dead_time = 0.0
    if getattr(options, "act_map", None) is not None:
        out.psi_gain_positive = out.psi_gain_negative = None
    if getattr(options, "act_delay", None) is not None:
        out.dead_time = 0.0
    return out


def wrap(actuator, options, timestep, plant=None):
    """`actuator` itself when every element is off, so the plant is bit-identical."""
    if getattr(options, "telescope_lost_motion", None) is not None and not (
            active(options) and (options.act_chain is None or not chain_axes(options)[TELE])):
        raise SystemExit("--telescope-lost-motion needs the telescope on the --act-* layer")
    if getattr(options, "slew_one", None) is not None:
        if plant is None or getattr(options, "slew_ring", False) or any(
                getattr(options, k, None) is not None for k in ("slew_hold", "valve_hold")):
            raise SystemExit("--slew-one needs the plant, no --slew-ring, --slew-hold, --valve-hold")
        return SlewOne(actuator, options, timestep, plant)
    if chain_on(options):
        layer = (Chain if chain_axes(options).all() else Hybrid)(actuator, options, timestep)
    else:
        layer = Actuation(actuator, options, timestep) if active(options) else actuator
    if getattr(options, "act_descent", False) and not hasattr(layer, "observe_load"):
        raise SystemExit("--act-descent needs the boom on the --act-* layer")
    if getattr(options, "chain_creep", None) is not None:
        layer = Creep(layer, actuator, options)
    if getattr(options, "slew_ring", False):
        if plant is None:
            raise SystemExit("--slew-ring needs the plant")
        layer = Ring(layer, plant, options, actuator)
    if getattr(options, "slew_hold", None) is not None:
        if plant is None or getattr(options, "slew_ring", False) or not (
                chain_on(options) and chain_axes(options)[AXES.index("sw")]):
            raise SystemExit("--slew-hold needs the plant and the slew on the chain, no --slew-ring")
        layer = Hold(layer, actuator, plant, options.slew_hold)
    if getattr(options, "valve_hold", None) is not None:
        if not active(options) or getattr(options, "slew_hold", None) is not None:
            raise SystemExit("--valve-hold needs the chain or the --act-* layer, no --slew-hold")
        layer = ValveHold(layer, actuator, options)
    return layer


class Actuation:
    def __init__(self, inner, options, timestep) -> None:
        self.inner, self.dt = inner, float(timestep)
        p = parameters(options)
        on = chain_axes(options, "act_axes")
        self.map_on = options.act_map is not None
        self.lost = getattr(options, "telescope_lost_motion", None)
        if self.lost is not None:
            with open(self.lost) as f:
                q = json.load(f)
            for side in ("positive", "negative"):
                p[f"map_{side}"]["sa"] = q[side]
            self.lost = np.array([q["pull_in_m"], q["push_out_m"]])
            self.valve = q.get("valve")
        if self.map_on:
            scale = on * options.act_map * np.array([p["map_scale"][a] for a in AXES])
            self.gain = {
                side: 1.0 + scale[:, None]
                * (np.array([p[f"map_{side}"][a] for a in AXES], float) - 1.0)
                for side in ("positive", "negative")
            }
            self.knots = {side: [(np.array(MAP_SPEED), g) for g in self.gain[side]]
                          for side in self.gain}
            for a, edges in p["map_edge"].items():
                i = AXES.index(a)
                for side, edge in zip(("positive", "negative"), edges):
                    if edge is not None and on[i]:
                        x, y = self.knots[side][i]
                        self.knots[side][i] = (np.r_[0.0, edge, x], np.r_[0.0, 0.0, y])
        self.key = {}  # axis -> per side (sp on the day's Psi -> u on Psi_1118)
        if getattr(options, "act_psi_key", False) and options.chain_psi == "1116":
            grid = np.r_[0.0, np.geomspace(1e-9, 1.0, 1500)]
            chained = chain_axes(options) if chain_on(options) else np.zeros(len(AXES), bool)
            for a in psi.PSI_1116:
                if on[AXES.index(a)] and not chained[AXES.index(a)]:
                    sides = []
                    for sg in (1.0, -1.0):
                        sp = np.maximum.accumulate(np.abs(psi.psi(a, sg * grid)))
                        sides.append((sp, grid))
                    self.key[AXES.index(a)] = sides
        delay = np.zeros(len(AXES))
        if chain_on(options) or options.act_delay is not None:  # chain_options took C3's out
            fit = getattr(inner, "fit", None) or inner.c3.fit  # --plant hyd: under .c3
            delay[:] = fit.dead_time_s if options.dead_time is None else options.dead_time
        if options.act_delay is not None:
            delay = np.where(on, options.act_delay * np.array([p["dead_time_s"][a] for a in AXES]),
                             delay)
        if self.lost is not None and self.valve:
            delay[TELE] = self.valve["shut_s"]
            self.n_open = int(round(self.valve["open_s"] / self.dt))
        self.n_delay = np.round(delay / self.dt).astype(int)
        nan = float("nan")
        stick = options.act_stick
        self.sticks = on & np.array([stick is not None and a in p["release"] for a in AXES])
        s = 0.0 if stick is None else stick
        if self.lost is not None:
            self.sticks[TELE] = False
        self.th_pos = s * np.array([p["breakaway_positive"].get(a) or 0.0 for a in AXES])
        self.th_neg = s * np.array([p["breakaway_negative"].get(a) or 0.0 for a in AXES])
        self.release = np.array([p["release"].get(a, nan) for a in AXES])
        self.descent = p["descent"] if getattr(options, "act_descent", False) else None
        self.share = None  # carried share of the payload; None: jaws empty
        self.reset()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def observe_load(self, share) -> None:
        self.share = share

    def lowering(self, u) -> float:
        """Delivered boom velocity for u < 0 with a block in the jaws."""
        d, s = self.descent, -u
        if s >= d["crawl"]:
            return u * np.interp(s, d["speed"], d["gain"])
        return d["slope"] * u - d["offset"] * min(1.0, s / d["fade"])

    def reset(self, tau=None, u=None) -> None:
        self.inner.reset(tau, u)
        u0 = np.zeros(len(AXES)) if u is None else np.asarray(u, float).reshape(len(AXES))
        self.boom = u0[HA]  # lag state
        self.history = np.tile(u0, (int(self.n_delay.max()) + 1, 1))  # moving start = steady
        self.head = 0
        self.moving = np.where(self.sticks, np.sign(u0) * (np.abs(u0) >= self.release), 0.0)
        self.integral = np.zeros(len(AXES))
        self._last = None
        self.shut = u0 == 0.0  # delayed command 0, per axis
        self.taken = 0.5 * (1.0 + np.sign(u0[TELE]))  # telescope: 0 pulling in .. 1 pushing out
        self.tele_side, self.tele_since = np.sign(u0[TELE]), np.inf

    def shape(self, u) -> np.ndarray:
        if not self.map_on:
            return u
        if self._last is not None and np.array_equal(u, self._last[0]):
            return self._last[1]  # u is held over the control tick
        v = u.copy()
        for i, sides in self.key.items():
            sp, grid = sides[int(u[i] < 0.0)]
            day = abs(psi.psi(AXES[i], u[i], table=psi.PSI_1116))
            v[i] = np.sign(u[i]) * np.interp(day, sp, grid)  # the 11-18 command with that sp
        gain = np.empty(len(AXES))
        for i in range(len(AXES)):
            x, table = self.knots["positive" if v[i] >= 0.0 else "negative"][i]
            gain[i] = np.interp(abs(v[i]), x, table)
        self._last = (u.copy(), gain * v)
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
        if self.lost is not None:
            v, side = u[TELE], np.sign(u[TELE])
            self.tele_since = self.tele_since + 1 if side == self.tele_side else 0
            self.tele_side = side
            if self.valve and self.tele_since < self.n_open:
                v = 0.0
            travel = self.lost[int(v > 0.0)]
            x = self.taken + v * self.dt / travel
            self.taken = min(1.0, max(0.0, x))
            out[TELE] = (x - self.taken) * travel / self.dt
        return out

    def command(self, u) -> np.ndarray:
        u = np.asarray(u, float).reshape(len(AXES))
        if self.descent is None:
            out = self.delay(self.shape(u))
            self.shut = out == 0.0
            return self.stick(out)
        out = self.shape(u).copy()
        if self.share is not None and u[HA] < 0.0:
            out[HA] = self.lowering(u[HA])
        out = self.delay(out)
        self.shut = out == 0.0
        self.boom += (1.0 - np.exp(-self.dt / self.descent["lag_s"])) * (out[HA] - self.boom)
        out[HA] = self.boom
        return self.stick(out)

    def step(self, u, dq) -> np.ndarray:
        return self.inner.step(self.command(u), dq)


def floor(x, y, at, v):
    """H >= v from |sp| = at up; at None: as is."""
    if at is None:
        return x, y
    keep = x < at
    below = np.interp(at, x, y)
    return (np.r_[x[keep], at - 1e-12, at, x[~keep]],
            np.r_[y[keep], below, max(v, below), np.maximum(y[~keep], v)])


class Chain:
    """u -> Psi -> sp -> dead time -> hysteresis -> H -> lag -> lost motion -> C3."""

    def __init__(self, inner, options, timestep) -> None:
        self.inner, self.dt = inner, float(timestep)
        p = parameters(options)
        self.table = psi.PSI_1116 if options.chain_psi == "1116" else None
        n = len(AXES)
        on = {k: getattr(options, f"chain_{k}") for k in ("hyst", "floor", "band", "backlash")}
        self.h = []
        for a in AXES:
            sides = []
            for j, (s, g) in enumerate(zip("+-", p["chain_gain"][a])):
                x = 1e-3 * np.array(p[f"{a}{s}"][0])
                y = 1e-3 * options.act_chain * g * np.array(p[f"{a}{s}"][1])
                at = (p["chain_step_flow"].get(a) or (None, None))[j]
                if options.chain_step_flow and at is not None:
                    y[np.argmin(np.abs(x - 1e-3 * at[0]))] = 1e-3 * options.act_chain * g * at[1]
                at = (p["chain_floor"].get(a) or (None, None))[j]
                if on["floor"] is not None and at is not None:
                    x, y = floor(x, y, 1e-3 * at[0], 1e-3 * on["floor"] * at[1])
                sides.append((x, y))
            self.h.append(sides)
        self.edge = np.array([[np.interp(EDGE_V, v, x) for x, v in sides] for sides in self.h])
        self.step0 = np.array([[abs(psi.psi(a, sg * 1e-9, table=self.table)) for sg in (1, -1)]
                               for a in AXES])
        pair = lambda x: np.broadcast_to(np.asarray(x, float), 2)  # noqa: E731  S or (S+, S-)
        self.psi_step = None if options.chain_psi_step is None else pair(options.chain_psi_step)
        self.db = pair(options.chain_deadband)
        if not ((0.0 <= self.db) & (self.db < 2.0)).all():
            raise SystemExit("--chain-deadband: 0 <= scale < 2")
        self.hyst = np.array([np.zeros(2) if on["hyst"] is None else 1e-3 * np.multiply(
            on["hyst"], p["chain_hyst"].get(a, 0.0)) for a in AXES])  # (+, -)
        self.hyst_top = 1e-3 * np.array([p["chain_hyst_top"].get(a, np.inf) for a in AXES])
        self.dead_open = [AXES.index(a) for a in p["chain_dead_open"]]
        self.lost = np.zeros((n, 2))  # travel taken up before the joint moves, +, -
        self.relax = np.zeros(n)  # 1/s
        for i, a in enumerate(AXES):
            if on["band"] is not None and a in p["chain_band"]:
                self.lost[i] = (on["band"] * options.chain_compliance
                                * np.array(p["chain_band"][a]) * p["chain_compliance"][a])
                self.relax[i] = 1.0 / p["chain_relax_s"][a]
            if on["backlash"] is not None:
                self.lost[i] += 0.5 * on["backlash"] * p["chain_backlash"].get(a, 0.0)
        self.band_load = {} if on["band"] is None else {
            AXES.index(a): (np.array(v, float), on["band"] * options.chain_compliance
                            * p["chain_compliance"][a][0]) for a, v in p["chain_band_load"].items()}
        self.p_rec, self.share = False, 0.0
        self.n_delay = np.round(np.array([p["chain_dead_time_s"][a] for a in AXES])
                                / self.dt).astype(int)
        lag = np.array([p["chain_lag_s"][a] for a in AXES])
        self.alpha = np.where(lag > 0.0, 1.0 - np.exp(-self.dt / np.where(lag > 0, lag, 1)), 1.0)
        self.p_a = p["chain_p_A"]["ha"]
        for i in self.band_load:
            high, low = self.limits(i)
            self.lost[i] = (high, -low)
        self.reset()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def observe(self, p_a) -> None:
        """Boom chamber pressure, bar, for Psi's boom-lowering schedule."""
        self.p_a, self.p_rec = p_a, True

    def observe_share(self, share) -> None:
        self.share = share or 0.0

    def limits(self, i):
        """Lost-motion limits (+, -), rad; under chain_band_load taken = 0 at pA - pB = 0."""
        if i not in self.band_load:
            return self.lost[i, 0], -self.lost[i, 1]
        (c0, c1, f0, f1, lo, hi), comp = self.band_load[i]
        p = self.p_a if self.p_rec else lo + self.share * (hi - lo)
        return comp * (c0 + c1 * p + f0 + f1 * p), comp * (c0 + c1 * p - f0 - f1 * p)

    def reset(self, tau=None, u=None) -> None:
        self.inner.reset(tau, u)
        n = len(AXES)
        v0 = np.zeros(n) if u is None else np.asarray(u, float).reshape(n)
        sp0 = np.array([self.h_inverse(i, x) for i, x in enumerate(v0)])
        self.history = np.tile(sp0, (int(self.n_delay.max()) + 1, 1))  # moving start = steady
        self.head = 0
        self.reach = np.abs(sp0)  # |sp| H is read at, hysteresis state
        self.side = np.sign(sp0)
        self.v = v0.copy()
        moving = np.where(np.abs(v0) > MOVING_V, np.sign(v0), 0.0)
        self.taken = np.where(moving > 0, self.lost[:, 0],
                              np.where(moving < 0, -self.lost[:, 1], 0.0))
        for i in self.band_load:
            self.taken[i] = self.limits(i)[0 if moving[i] > 0 else 1] if moving[i] else 0.0
        self._last = None
        self.shut = sp0 == 0.0  # delayed setpoint 0, per axis

    def h_inverse(self, i, v) -> float:
        x, y = self.h[i][0 if v >= 0 else 1]
        return float(np.sign(v) * np.interp(abs(v), y, x))

    def sp(self, u) -> np.ndarray:
        if self._last is not None and np.array_equal(u, self._last[0]):
            return self._last[1]  # u is held over the control tick
        out = np.array([psi.psi(a, u[i], {"p_A": self.p_a} if a == "ha" else None,
                                table=self.table) for i, a in enumerate(AXES)])
        if self.psi_step is not None:
            side = (u < 0).astype(int)
            idx = np.arange(len(AXES))
            shift = (self.psi_step * self.db)[side] * self.edge[idx, side] - self.step0[idx, side]
            out = np.where(u != 0.0, out + np.sign(u) * shift, 0.0)
        self._last = (u.copy(), out)
        return out

    def H(self, i, sp, reach) -> float:
        """H at |sp| = reach, edge s (H = EDGE_V) moved to db x s: [0, s] squeezed into [0, db s],
        the curve above shifted down by (1 - db) s, v less (1 - db) EDGE_V fading out by 2 s so
        H stays continuous and db 0 opens from v = 0. db > 1: [0, s] stretched, v as is."""
        if sp == 0.0:
            return 0.0
        j = int(sp < 0)
        x, y = self.h[i][j]
        e, s, db = reach, self.edge[i, j], self.db[j]
        lower = 0.0
        if db != 1.0 and s > 0.0:
            k = db * s
            if e < k:
                return float(np.copysign(min(db, 1.0) * np.interp(e / db, x, y), sp))
            lower = max(0.0, 1.0 - db) * EDGE_V * max(0.0, (2.0 * s - e) / (2.0 * s - k))
            e += s - k
        v = np.interp(e, x, y) if e <= x[-1] else y[-1] * e / x[-1]
        return float(np.copysign(v - lower, sp))

    def delay(self, sp) -> np.ndarray:
        size = len(self.history)
        self.head = (self.head + 1) % size
        self.history[self.head] = sp
        return self.history[(self.head - self.n_delay) % size, np.arange(len(AXES))]

    def step(self, u, dq) -> np.ndarray:
        return self.inner.step(self.command(u), dq)

    def command(self, u) -> np.ndarray:
        u = np.asarray(u, float).reshape(len(AXES))
        now = self.sp(u)
        sp = self.delay(now)
        for i in self.dead_open:
            sp[i] = np.sign(sp[i]) * min(abs(sp[i]), abs(now[i])) if sp[i] * now[i] > 0.0 else 0.0
        self.shut = sp == 0.0
        target = np.empty(len(AXES))
        self.reach[np.sign(sp) != self.side] = 0.0  # through closed: rising again
        self.side = np.sign(sp)
        for i in range(len(AXES)):
            mag = abs(sp[i])
            self.reach[i] = min(max(self.reach[i], mag), mag + self.hyst[i, int(sp[i] < 0)])
            if mag > self.hyst_top[i]:
                self.reach[i] = mag
            target[i] = self.H(i, sp[i], self.reach[i])
        self.v += self.alpha * (target - self.v)
        out = self.v.copy()
        for i in np.flatnonzero(self.lost.any(axis=1)):
            taken = self.taken[i] + out[i] * self.dt
            high, low = self.limits(i)
            out[i] = (max(0.0, taken - high) + min(0.0, taken - low)) / self.dt
            self.taken[i] = min(high, max(low, taken))
            if sp[i] == 0.0:
                self.taken[i] -= self.relax[i] * self.taken[i] * self.dt
        return out


class Hybrid:
    """--chain-axes through the chain, the other axes through the --act-* layer."""

    def __init__(self, inner, options, timestep) -> None:
        self.inner, self.mask = inner, chain_axes(options)
        self.chain = Chain(inner, options, timestep)
        self.empirical = Actuation(inner, options, timestep)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def observe(self, p_a) -> None:
        self.chain.observe(p_a)

    def observe_load(self, share) -> None:
        self.empirical.observe_load(share)
        self.chain.observe_share(share)

    @property
    def shut(self) -> np.ndarray:
        return np.where(self.mask, self.chain.shut, self.empirical.shut)

    def reset(self, tau=None, u=None) -> None:
        self.chain.reset(tau, u)
        self.empirical.reset(tau, u)

    def command(self, u) -> np.ndarray:
        return np.where(self.mask, self.chain.command(u), self.empirical.command(u))

    def step(self, u, dq) -> np.ndarray:
        return self.inner.step(self.command(u), dq)


class Creep:
    """--chain-creep on the command `layer` delivers to C3 (`inner`; layer = inner: plain C3)."""

    def __init__(self, layer, inner, options) -> None:
        self.layer, self.inner = layer, inner
        if not _CREEP_RNG:
            _CREEP_RNG.append(stream(getattr(options, "seed", None), "creep"))
        self.rate = np.zeros(len(AXES))
        for a, (mean, sd) in parameters(options)["chain_creep"].items():
            self.rate[AXES.index(a)] = options.chain_creep * (
                mean + sd * _CREEP_RNG[0].standard_normal())
        self.on = self.rate != 0.0

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def reset(self, tau=None, u=None) -> None:
        self.layer.reset(tau, u)

    def command(self, u) -> np.ndarray:
        u = np.asarray(u, float).reshape(len(AXES))
        out = u if self.layer is self.inner else self.layer.command(u)
        if self.on.any() and u[AXES.index("ha")] < 0.0:
            out = np.where(self.on, out + np.where(np.abs(u) < EDGE_V, self.rate, 0.0), out)
        return out

    def step(self, u, dq) -> np.ndarray:
        return self.inner.step(self.command(u), dq)


class Hold:
    """--slew-hold on `layer`: slew frictionloss F on `plant` while the slew valve is shut."""

    def __init__(self, layer, inner, plant, half) -> None:
        self.layer, self.inner, self.plant, self.half = layer, inner, plant, float(half)
        self.chain = layer if isinstance(layer, Chain) else layer.chain
        self.sw = AXES.index("sw")
        self.dof = plant._planned_dof[self.sw]
        model = plant.model
        model.dof_solref[self.dof] = (2.0 * model.opt.timestep, 1.0)  # as Ring
        model.dof_solimp[self.dof, :2] = 0.9999
        self.held = False

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def reset(self, tau=None, u=None) -> None:
        self.layer.reset(tau, u)
        self.held = False
        self.plant.model.dof_frictionloss[self.dof] = 0.0

    def command(self, u) -> np.ndarray:
        return self.layer.command(u)

    def step(self, u, dq) -> np.ndarray:
        v = self.layer.command(u)
        shut = bool(self.chain.shut[self.sw])
        if self.held and not shut:
            self.inner.tau[self.sw] = self.plant.h_eff[self.sw]
        self.held = shut
        self.plant.model.dof_frictionloss[self.dof] = self.half if shut else 0.0
        return self.inner.step(v, dq)


class ValveHold:
    """--valve-hold on `layer`: C3's k x scale on the axes whose valve is shut."""

    def __init__(self, layer, inner, options) -> None:
        self.layer, self.inner = layer, inner
        self.k = inner._k * np.asarray(options.valve_hold, float)

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def reset(self, tau=None, u=None) -> None:
        self.layer.reset(tau, u)

    def command(self, u) -> np.ndarray:
        return self.layer.command(u)

    def step(self, u, dq) -> np.ndarray:
        v = self.layer.command(u)
        k = self.inner._k  # as fitted, or world.hold_k's
        self.inner._k = np.where(self.layer.shut, self.k, k)
        tau = self.inner.step(v, dq)
        self.inner._k = k
        return tau


class Ring:
    """--slew-ring on `layer`: the slew joint's frictionloss on `plant`, set before each step."""

    def __init__(self, layer, plant, options, c3=None) -> None:
        self.layer, self.model = layer, plant.model
        self.k = float(getattr(c3, "_k", [np.nan])[0])  # C3 slew k, logged
        self.f0, self.f1 = parameters(options)["ring"]["sw"]
        self.dof = plant._planned_dof[AXES.index("sw")]
        self.model.dof_solref[self.dof] = (2.0 * self.model.opt.timestep, 1.0)  # as the mimics
        self.model.dof_solimp[self.dof, :2] = 0.9999
        self.boom = 0.0  # N m, C3's boom force

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def width(self) -> float:
        """Half width, N m."""
        return max(0.0, self.f0 + self.f1 * self.boom)

    def set(self, tau) -> None:
        self.boom = float(tau[AXES.index("ha")])
        self.model.dof_frictionloss[self.dof] = self.width()

    def reset(self, tau=None, u=None) -> None:
        self.layer.reset(tau, u)
        self.set(np.zeros(len(AXES)) if tau is None else np.asarray(tau, float).reshape(len(AXES)))
        print(f"slew ring: half width {self.width():.0f} N m at boom force {self.boom:.0f} N m "
              f"(f0 {self.f0:.1f}, f1 {self.f1:.5f}), C3 slew k {self.k:.0f} N m/rad", flush=True)

    def command(self, u) -> np.ndarray:
        return self.layer.command(u)

    def step(self, u, dq) -> np.ndarray:
        tau = self.layer.step(u, dq)
        self.set(tau)
        return tau


class SlewOne:
    """
    --slew-one: slew driven by two oil chambers, the other axes by the --act-* layer and C3.

    Psi -> sp; valve shuts `shut_s` after sp, opens once the delayed sp kept its side for `open_s`;
    one chamber filled by flow(|sp|) with a lag, the other drained through `outlet`; shut: both trapped.
    Torque pA - pB - zero; Coulomb friction F0 + F1 x boom force and viscous damping in the joint.
    With `valve` in the file the inlet follows the valve current as read on the crane instead of a lag
    from the opening: sp `value_s` ago through `lag_s`, `short` less for `flat_s` after an opening, whole
    at `full_s`; `outlet_table` over the current.
    """

    def __init__(self, inner, options, timestep, plant) -> None:
        self.inner, self.layer = inner, Actuation(inner, options, timestep)
        self.dt, self.model, self.dof = float(timestep), plant.model, plant._planned_dof[0]
        with open(options.slew_one) as f:
            p = self.p = json.load(f)
        self.flows = [np.array(p[k], float) for k in ("flow_left", "flow_right")]
        self.n_shut, self.n_open = (int(round(p[k] / self.dt)) for k in ("shut_s", "open_s"))
        self.current = p.get("valve")
        self.alpha = 1.0 - np.exp(-self.dt / (self.current or p)["lag_s"])
        self.table = psi.PSI_1116 if options.chain_psi == "1116" else None
        limit = getattr(inner, "_tau_max", None)  # as C3's block 4
        self.top = np.inf if limit is None else p["tank"] + limit[0]
        self.model.dof_damping[self.dof] = p["damping"]
        self.model.dof_solref[self.dof] = (2.0 * self.model.opt.timestep, 1.0)  # as Ring
        self.model.dof_solimp[self.dof, :2] = 0.9999
        self.fine = None
        if "slew-fine" in (getattr(options, "change", None) or ()):
            from changes import FineValve

            self.fine = FineValve(options, self.dt, self.current["outlet_table"][1][0] / self.flows[0][1][2])
        self.reset()

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def sp(self, u) -> float:
        """Slew setpoint; replays put the recorded one here."""
        if u != self._last[0]:  # u is held over the control tick
            self._last = (u, float(psi.psi("sw", u, table=self.table)))
        return self._last[1]

    def flow(self, sp) -> float:
        x, y = self.flows[int(sp < 0.0)]
        s = abs(sp)
        return float(np.interp(s, x, y)) if s <= x[-1] else y[-1] * s / x[-1]

    def reset(self, tau=None, u=None) -> None:
        """At rest: chambers carry tau, the lower one at the tank's pressure; moving: valve steady."""
        self.layer.reset(tau, u)
        self._last = (0.0, 0.0)
        v = 0.0 if u is None else float(np.asarray(u, float).reshape(len(AXES))[0])
        x, y = self.flows[int(v < 0.0)]
        sp = 0.0 if abs(v) < MOVING_V else float(np.copysign(np.interp(abs(v), y[1:], x[1:]), v))
        self.history, self.head = np.full(self.n_shut + 1, sp), 0
        self.side, self.since, self.q_in = np.sign(sp), self.n_open, self.flow(sp) if sp else 0.0
        self.i, self.open_s = abs(sp), 1.0 if sp else 0.0  # valve current / 3.03, time since the opening
        p = (0.0 if tau is None else float(np.asarray(tau, float).reshape(len(AXES))[0])) + self.p["zero"]
        self.pressures(max(p, 0.0), max(-p, 0.0))
        if self.fine is not None:
            self.fine.reset()

    def pressures(self, a, b) -> None:
        """Chambers over the tank's pressure, N m, and the friction they work against."""
        self.pa, self.pb = self.p["tank"] + a, self.p["tank"] + b
        self.out()

    def out(self) -> float:
        tau = self.pa - self.pb - self.p["zero"]
        f0, f1 = self.p["friction"]
        self.inner.tau[0] = tau
        self.model.dof_frictionloss[self.dof] = f0 + f1 * max(0.0, self.inner.tau[HA])
        return tau

    def chambers_bar(self):
        return self.pa / NM_BAR, self.pb / NM_BAR, self.side * self.q_in

    def valve(self, sp):
        """Setpoint the spool stands at, 0 shut."""
        self.head = (self.head + 1) % len(self.history)
        self.history[self.head] = sp
        d = self.history[(self.head + 1) % len(self.history)]
        side = np.sign(d)
        self.since = self.since + 1 if side == self.side else 0
        self.side = side
        return d if self.since >= self.n_open else 0.0

    def chambers(self, sp, dq, u=0.0) -> None:
        p, k = self.p, self.p["chamber_stiffness"]
        d = self.valve(sp)
        if d == 0.0:
            self.q_in, self.i, self.open_s = 0.0, 0.0, 0.0
            if self.fine is not None:
                v = self.fine.step(u, self.pa - self.pb - p["zero"])
                left = np.exp(-k * self.fine.back * abs(v) * self.dt)
                if v > 0.0:
                    self.pa, self.pb = self.pa + k * v * self.dt, p["tank"] + left * (self.pb - p["tank"])
                elif v < 0.0:
                    self.pa, self.pb = p["tank"] + left * (self.pa - p["tank"]), self.pb - k * v * self.dt
        else:
            wide = (self.by_current if self.current else self.by_lag)(d)
            left = np.exp(-k * p["outlet"] * wide * self.dt)
            if d > 0.0:
                self.pa, self.pb = self.pa + k * self.q_in * self.dt, p["tank"] + left * (self.pb - p["tank"])
            else:
                self.pa, self.pb = p["tank"] + left * (self.pa - p["tank"]), self.pb + k * self.q_in * self.dt
        x = k * dq * self.dt
        self.pa = min(self.top, max(p["tank"], self.pa - x))
        self.pb = min(self.top, max(p["tank"], self.pb + x))

    def by_lag(self, d) -> float:
        """Inlet flow from the opening through a lag; returns the outlet over `outlet`."""
        self.q_in += self.alpha * (self.flow(d) - self.q_in)
        return max(1.0, abs(d) / self.p["outlet_wide"])

    def by_current(self, d) -> float:
        v, n = self.current, len(self.history)
        x = self.history[(self.head - int(round(v["value_s"] / self.dt))) % n]
        x = abs(x if x * d > 0.0 else d)
        gone = min(1.0, max(0.0, (v["full_s"] - self.open_s) / (v["full_s"] - v["flat_s"])))
        self.i += self.alpha * (max(x - v["short"][int(d < 0.0)] * gone, 1e-6) - self.i)
        self.open_s += self.dt
        self.q_in = self.flow(np.copysign(self.i, d))
        return float(np.interp(self.i, *v["outlet_table"])) / self.p["outlet"]

    def command(self, u) -> np.ndarray:
        return self.layer.command(u)

    def step(self, u, dq) -> np.ndarray:
        self.inner.step(self.layer.command(u), dq)
        u = float(u[0])
        self.chambers(self.sp(u if self.fine is None else self.fine.main(u)), float(dq[0]), u)
        self.out()
        return self.inner.tau.copy()
