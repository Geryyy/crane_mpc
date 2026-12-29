"""
Place sequence of the 18 Nov tree (concrete_block_behavior_tree fcb6834) on the sim world.

The block starts in the jaws at the recorded transfer start (pick and loaded lift not run).
Transfer (planner, JTC with C3 feed-forward) -> descent to place_z + 0.75 over the approach
point -> in-air loop (<= 4 passes, exit < 3 cm, off += miss / pass) -> entry a (down to
place_z + 0.35) -> entry b (level, 9.75 cm) -> re-fly <= 2x while > 2 cm short -> hold on
the measured pose -> set-down stroke until load-off (one re-entry after a high stop) ->
release -> empty lift -> lidar refine. Every move ends on the settle gate. A failed place
ends the wall (no retry from the transfer). K0 throughout; targets are block centres.
`--day 1116`: no re-fly (run_wall adds that tree's tilt leg to the approach).
`--pickup-shift`: the field's pickup -> first in-air pass offset change the sim lacks, per grasp;
`scan` biases the pickup reading, `motion` moves the block in the jaws before the approach,
`mixed` (18 Nov): radial misread, tangential motion.
`--crane-settings`: what the crane's tree did on 18 Nov where the above differs.
"""

import numpy as np
from actuation import stream
from detector import level
from moves import A2B_TCP_Z
from world import GRIP_Z, LOG, PLANNED, LoadOff, Track, wrap

WITHIN = 0.03  # m, in-air exit; run_wall --in-air-exit
REFLY = 0.02  # m short along the entry
AGAIN = 0.01  # m, --change near-lidar, reread: miss taken out before the stroke
HEIGHT_BAND = 0.20  # m, in-air height gate
SETTLE_TIMEOUT = 60.0  # s
LIFT_SD = 3.0  # subtree_lift: slow_down x3
TD_SCALE = 4.4  # stroke slow_down, SubTreePlaceFinish
JAWS_S = 1.9  # s, q9 0.15 m at 0.10 m/s, 0.25 m/s^2
# --release-seq, s from load-off: sum of the 18 Nov step medians (release_seq.json)
RELEASE_SEQ = {
    "off": 0.04,  # Deactivate controller: every setpoint 0 from +0.036
    "act": 2.93,  # jaws shut, controller off; then the gripper move holds station
    "free": 3.49,  # jaws 2 mm off the block (q9), 0.56 after the activation
    "end": 7.05,  # gripper move done, Deactivate controller
    "lift": 9.52,  # Activate controller for the empty lift
}
# --idle-off: WaitForMoveComplete "PI recovery hold", boom arm telescope (fcb6834)
RECOVER_TOL = np.array([0.005, 0.005, 0.02])  # rad, rad, m; hold_tolerance
RECOVER_RATE, RECOVER_S, RECOVER_MAX = 0.01, 0.5, 10.0  # rad/s (m/s), s, s
# --crane-settings, 18 Nov log (measured_base/settings/crane_steps.csv)
FINE_PACE = {"wall_2_1_d45": 0.5}  # x slow_down: corrections, entry b, re-flies; the tree changed after this wall
WAIT_S = 2.2  # s, plan + approval press before a move, controller off: median of 55; transfers 1.8
GOAL_S = 0.2  # s, joints inside the goal tolerance -> controller off
SCAN_S = 17.0  # s, two asks of 8 s for one detection
COM_CLAMP = 0.10  # m, subtree_pick_block
IN_HAND_SD = np.array([0.005, 0.025])  # m, radial / tangential, per grasp
# grasp_offset/offsets.csv first_air - pickup, n 26, less the sim's own (v6 -13 +- 19 / +3 +- 33)
PICKUP_SHIFT_MEAN = np.array([0.0, 0.027])  # m; tan field +29; radial mean flips sign by day
PICKUP_SHIFT_SD = np.array([0.031, 0.029])  # m; field within-day sd 36 / 45 in quadrature
PICKUP_MOVES = {"scan": (0, 0), "motion": (1, 1), "mixed": (0, 1)}  # radial, tangential in the jaws


class PlaceFailed(Exception):
    pass


def release_seq(options):
    """--release-seq times (RELEASE_SEQ, or the five given: run_wall checks them), None when off."""
    times = getattr(options, "release_seq", None)
    if times is None:
        return None
    return dict(zip(RELEASE_SEQ, times)) if times else RELEASE_SEQ


class Sequence:
    levers = change = ()
    in_hand = left = None  # last offset read in the jaws; pose believed when they opened
    slot = None  # run_wall's, for --gate-as-field
    reads_high = 0.0  # m, --tree-heights without --detector

    def __init__(self, world, moves, options, rng=None):
        self.w, self.mv, self.o, self.rng = world, moves, options, rng
        self.place_of, self.drive, self.near = (getattr(world, k, None) for k in ("place_of", "drive", "near"))  # --change
        self.sd = options.slow_down
        self.within = getattr(options, "in_air_exit", WITHIN)
        self.crane = getattr(options, "crane_settings", False)
        self.statics = getattr(options, "statics", None)
        heights = getattr(options, "tree_heights", None)
        self.reads_high = heights["reading_high_m"] if heights and not getattr(options, "detector", None) else 0.0
        self.levers = getattr(options, "lever", None) or ()
        self.change = getattr(options, "change", None) or ()
        self.told_error = stream(options.seed, f"told {options.plan}") if self.statics else None
        self.tol = 0.05  # rad (m), ex_goal_tolerance; lifts 0.20, entry 0.02
        self.sd_fine = self.sd * (FINE_PACE.get(options.plan, 1.0) if self.crane else 1.0)

    # --- primitives --------------------------------------------------------

    def run(self, seconds, until=None):
        end = self.w.t + seconds
        while self.w.t < end - 1e-9:
            self.w.tick()
            if until is not None and until():
                return True
        return False

    def execute(self, traj, watch=None, linger=0.0):
        """Play a trajectory; with a watch, stop on load-off. Returns the watch state or None."""
        times, q, dq, *eff = traj
        off = getattr(self.o, "idle_off", False)
        if self.crane and not self.w.jtc_on:
            self.run(WAIT_S)
        if off:  # Activate controller
            self.w.controller(True)
        self.w.watch = watch
        hit = lambda: watch.state is not None  # noqa: E731
        try:
            if watch is not None:
                self.run(0.6)  # still while the gate takes its reference
            self.w.go(
                times,
                q[:, PLANNED],
                dq[:, PLANNED],
                eff[0][:, PLANNED] if eff else None,
            )
            hit = hit if watch else None
            stopped = self.run(self.w.track.end - self.w.t + linger, hit)
            idle = off and (watch is None or watch.max_above < 0.0)  # not the stroke
            if self.crane and idle and not stopped:
                self.wait_goal(hit)
                stopped = self.run(GOAL_S, hit)
            if stopped:
                self.w.stop()
            state = None if watch is None else watch.state
            if idle and state is None:
                if watch is not None:
                    self.recover()
                self.w.controller(False)
            return state
        finally:
            self.w.watch = None

    def off_goal(self, rotator):
        """Any planned joint further than its tolerance off the last target."""
        return np.any(np.abs(self.w.feedback()[0] - self.w.track.q[-1]) > [self.tol] * 4 + [rotator])

    def wait_goal(self, hit):
        """FollowJointTrajectory: every joint inside the goal tolerance within goal_time."""
        if not self.run(5.0, lambda: (hit is not None and hit()) or not self.off_goal(self.tol)):
            raise PlaceFailed("goal not reached")

    def recover(self):
        """Hold until boom, arm, telescope are back on the goal and still (--idle-off)."""
        w = self.w
        since = [w.t]

        def calm():
            q, dq = w.feedback()
            miss = np.abs(q[1:4] - w.track.q[-1][1:4]) > RECOVER_TOL
            if miss.any() or np.abs(dq[1:4]).max() > RECOVER_RATE:
                since[0] = w.t
            return w.t - since[0] >= RECOVER_S

        if not self.run(RECOVER_MAX, calm) and self.crane:
            raise PlaceFailed("recovery hold")

    def settle(self, bound, hold_s):
        """Wait for max |dq tip, tilt| <= bound over hold_s, JTC holding."""
        self.calm(bound, hold_s)

    def calm(self, bound, hold_s, after=-np.inf):
        """`settle`, not before `after`, the plan's end."""
        since = [self.w.t]

        def calm():
            if self.w.mpc is not None and self.w.mpc.on and (why := self.w.mpc.stopped(self.w.t)):
                raise PlaceFailed(why)
            if np.abs(self.w.plant.dq[[4, 5]]).max() > bound or (
                self.crane and np.abs(self.w.feedback()[1]).max() > RECOVER_RATE
            ):
                since[0] = self.w.t
            return self.w.t - since[0] >= hold_s and self.w.t >= after and not (self.crane and self.off_goal(0.10))

        ok = self.run(max(after - self.w.t, 0.0) + SETTLE_TIMEOUT, calm)
        self.ev["settle_timeouts"] += not ok
        if self.crane and not ok:
            raise PlaceFailed("settle")

    def measure(self, block, window, ground=False):
        """Mean of the perception over `window` s at 10 Hz, JTC holding; no detection fails.

        A reading of the block in the jaws carries the placement's in-hand bias and gets the FK
        prior; `ground`: the sim's stand-in for a reading of the block on the ground (pickup),
        no bias, always absolute. `--measure relative`: the block and the target's reference
        block from one scan, reference at its refined pose, which is also its prior (blockpose
        request prior); a scan that misses the reference, or no reference (course start, plan
        targets), reads absolute (n_abs). `--statics`: in the truck's frame, as the FK; the height
        error of the block in the jaws not with `ground`.
        """
        if self.place_of is not None and block == self.w.carried and not ground:
            if self.place_of.along is None:  # long-read: once per grasp
                known, self.place_of = self.place_of, None
                try:
                    known.read(self.measure(block, 0.1))
                finally:
                    self.place_of = known
            return self.from_joints(window)
        if self.crane and block == self.w.carried and not ground and window > 0.1:
            return self.measure_in_hand(block, window)
        w, out = self.w, []
        ref = None if ground or self.o.measure == "absolute" else self.ref
        for _ in range(max(1, int(round(window / 0.1)))):
            self.run(0.1)
            cs = w.crane_state()
            cs["priors"] = {} if ref is None else {ref[0]: ref[1]}
            if block == w.carried:
                p, R = w.fk_tcp()
                cs["priors"][block] = np.r_[p + GRIP_Z * R[:, 2], np.arctan2(R[1, 0], R[0, 0])]
                if self.statics:
                    cs["priors"][block] = w.to_truck(cs["priors"][block], back=True)
            if getattr(self.o, "detector", None):
                cs["request"] = self.request(block, cs["priors"].get(block))
            m = d = None
            if "reading-exact" in self.levers:
                m = w.block_pose(block)
            elif self.near is not None and self.ref is not None and block == w.carried and not ground:
                m = self.near.read(self.ref)
                if m is not None:
                    out.append(m)
                    continue
            elif ref is not None:
                d = w.perception.measure_relative(w, block, ref[0], cs, self.o.mount)
                m = None if d is None else ref[1] + d
            if m is None:
                m = w.perception.measure_block(w, block, cs, self.o.mount)
                if self.statics and m is not None and "reading-exact" not in self.levers:
                    m = w.to_truck(m)
                    m[2] += self.reads_high
                    if block == w.carried and not ground:
                        m[2] += self.statics["in_jaw_lidar_height_error_m"]
                if "one-scan" in self.change and self.ref is not None and m is not None and block == w.carried and not ground:
                    m = self.against_first(m, cs)
            if self.o.measure == "relative" and not ground and m is not None:
                self.ev["n_abs" if d is None else "n_rel"] += 1
            if m is not None:
                out.append(m)
        if not out:
            raise PlaceFailed("no detection")
        out = np.array(out)
        out[:, 3] = out[0, 3] + wrap(out[:, 3] - out[0, 3])
        out = out.mean(axis=0)
        if block == self.w.carried and not ground:
            out[:2] += radial(w.fk_tcp()[0][:2]).T @ self.bias
        return out

    def against_first(self, m, cs):
        """--change one-scan: reading m of the block in the jaws, set against the first block's in the same scan; height kept."""
        w, (first, pose) = self.w, self.ref
        k8, rails = w.tool_frames()
        told = w.to_truck(pose, back=True) if self.statics else pose
        seen = w.perception.measure_block(w, first, {**cs, "request": dict(prior=level(told), mode="PLACED", k8=k8, rails=rails)}, self.o.mount)
        if seen is None:
            return m
        d = m - (w.to_truck(seen) if self.statics else seen)
        return np.r_[pose[:2] + d[:2], m[2], pose[3] + wrap(d[3], np.pi)]

    def request(self, block, fk):
        """What the tree tells the detector: the block's pose by the joints and the last offset read in the
        jaws (before the first: FK), the tool's frames. The pickup reading too is of a block in the jaws:
        here it hangs, and asked as one on the ground the detector finds none that high."""
        w = self.w
        if self.in_hand is not None and block == w.carried:
            believed = self.by_joints()
        else:
            believed = self.left if block != w.carried else None
        if believed is not None and self.statics:
            believed = w.to_truck(believed, back=True)
        k8, rails = w.tool_frames()
        mode = "GRASPED" if block == w.carried else "PLACED"
        return dict(prior=level(fk if believed is None else believed), mode=mode, k8=k8, rails=rails)

    def leave(self):
        self.left = None if self.in_hand is None else self.by_joints()

    def by_joints(self):
        """Block in the jaws, (x, y, z, yaw): TCP x the last offset read."""
        if self.place_of is not None:
            return self.place_of.block()
        p, R = self.w.fk_tcp()
        return np.r_[p + R @ self.in_hand[0], self.in_hand[1] + np.arctan2(R[1, 0], R[0, 0])]

    def measure_in_hand(self, block, window, again=False):
        """SubTreeMeasureInHand: one scan gives the block in the TCP frame, the joints carry it."""
        end = self.w.t + SCAN_S
        while True:
            try:
                m = self.measure(block, 0.1)
                break
            except PlaceFailed:
                if self.w.t > end:
                    raise
        p, R = self.w.fk_tcp()
        self.in_hand = R.T @ (m[:3] - p), m[3] - np.arctan2(R[1, 0], R[0, 0])
        if "two-reads" in self.change and not again:
            c, yaw = self.in_hand
            self.measure_in_hand(block, 0.1, again=True)
            self.in_hand = (c + self.in_hand[0]) / 2, yaw + wrap(self.in_hand[1] - yaw, np.pi) / 2
        return self.from_joints(window)

    def from_joints(self, window):
        """MeasureBlockFromGripper: TCP x the last in-hand offset, mean over `window` s at 10 Hz."""
        if self.place_of is not None:  # --change seat, tracker
            out = []
            for _ in range(int(round(window / 0.1))):
                self.run(0.1)
                out.append(self.place_of.block())
            return np.mean(out, axis=0)
        c, yaw = self.in_hand
        out = []
        for _ in range(int(round(window / 0.1))):
            self.run(0.1)
            p, R = self.w.fk_tcp()
            out.append(p + R @ c)
        return np.r_[np.mean(out, axis=0), wrap(yaw + np.arctan2(R[1, 0], R[0, 0]))]

    def descend(self, xy, z, fine=False):
        """SubTreeDescendTo, loaded: grip move watched for load-off, then the settle gate."""
        sd = self.sd_fine if fine else self.sd
        traj = self.mv.grip(self.w.q, np.r_[xy, z], self.tool_yaw, gt_descend, sd)
        if traj is None:
            raise PlaceFailed("descend IK")
        self.cmds.append((self.w.t, np.asarray(xy, float).copy()))
        state = self.execute(traj, LoadOff(self.T[2], max_above=-1.0, floor=10.0))
        if state is None:
            self.settle(0.05, 2.7)
        return state

    def trim_slew(self):
        """--lever slew-trim: controller on again on the last goal until the slew's encoder is within 1 mrad of it, two tries or 6 s."""
        w, goal, t0 = self.w, self.w.track.q[-1].copy(), self.w.t
        off = lambda: w.feedback()[0][0] - goal[0]  # noqa: E731
        first = off()
        for _ in range(2):
            if abs(off()) <= 1e-3:
                break
            w.controller(True)
            w.track = Track.hold(w.t, goal)
            self.run(3.0, lambda: abs(off()) <= 1e-3)
            w.controller(False)
            self.run(0.3)  # valve shuts, column runs on
        if w.t > t0:
            self.settle(0.05, 0.5)
        self.ev.setdefault("trim", []).append((first, off(), w.t - t0))

    def lift(self, loaded, off_after=False):
        if "slew-ideal" in self.levers:
            self.w.rail_slew(False)
        self.tol = 0.20
        slow = LIFT_SD if loaded or not self.crane else 1.0
        traj = self.mv.grip(self.w.q, None, self.tool_yaw, gt_lift, self.sd * slow)
        if traj is None:
            raise PlaceFailed("lift IK")
        self.execute(traj)
        if off_after:  # Deactivate controller, then the settle wait
            self.w.controller(False)
        self.settle(0.1, 2.7 if loaded else 0.3)

    def phase(self, name):
        self.ev["phases"].append((name, self.w.t))

    # --- the place subtree ---------------------------------------------------

    def place(self, block, T, yaw, A, ref=None, hold=(0.0, 0.0)):
        """Place `block` at T (K0 xyz) with block yaw `yaw` via approach A (xy). Returns events.

        ref: (block id, refined K0 pose) the target was set relative to, or None. hold: K0 xy the
        block moves when the jaws open after a landed stroke (contact hold-off).
        """
        self.T, self.A = np.asarray(T, float), np.asarray(A, float)[:2]
        self.hold = np.asarray(hold, float)
        self.ref = None if ref is None else (ref[0], np.asarray(ref[1], float))
        R = self.w.fk_tcp()[1]
        now = np.arctan2(R[1, 1], R[0, 1])  # phi_tool: jaw (TCP y) heading
        self.tool_yaw = now + wrap(yaw + np.pi / 2 - now, np.pi)  # OptimizeTargetAngle
        self.block, self.cmds = block, []
        self.in_hand = self.left = None
        self.bias = (
            self.w.rng.normal(0.0, np.multiply(self.o.in_hand_bias, IN_HAND_SD))
            if np.any(self.o.in_hand_bias)
            else np.zeros(2)
        )
        mode = getattr(self.o, "pickup_shift", None)
        self.shift = self.rng.normal(PICKUP_SHIFT_MEAN, PICKUP_SHIFT_SD) if mode else np.zeros(2)
        ev = self.ev = {
            "block": block,
            "phases": [],
            "passes": [],
            "steps": [],
            "early": 0,
            "n_pass": 0,
            "n_refly": 0,
            "n_entries": 0,
            "n_rel": 0,
            "n_abs": 0,
            "settle_timeouts": 0,
            "status": "ok",
            "t0": self.w.t,
        }
        if mode:
            ev["pickup_shift"] = self.shift
        if self.crane:
            ev["retry"] = ""
        if getattr(self.o, "gate_as_field", None) is not None:
            ev.update(gate=[], went_on=0)
        try:
            self._place()
        except PlaceFailed as why:
            ev["status"] = str(why)
        ev["cmds"], ev["t1"] = self.cmds, self.w.t
        return ev

    def _place(self):
        w, ev = self.w, self.ev
        self.phase("pickup")
        if getattr(self.o, "idle_off", False):
            w.controller(False)
        g = self.pickup_offset()
        try:
            clear = self.approach(g)
        except PlaceFailed as why:
            if not self.crane:
                raise
            ev["retry"] = str(why)  # SubTreePlaceBlock: once more from the transfer
            w.controller(False)
            clear = self.approach(g)
        if not clear:
            return self.early_contact()
        self.phase("entry")
        if self.entry() is not None:
            return self.early_contact()
        self.phase("stroke")
        state = self.stroke()
        if state == "early" and not self.crane_went_on(state):
            ev["early"] += 1
            if self.crane:  # ForceFailure: Deactivate controller
                self.w.controller(False)
            self.lift(loaded=True)
            self.phase("entry")
            if self.entry() is not None:
                raise PlaceFailed("re-entry met something")
            self.phase("stroke")
            state = self.stroke()
        if state != "landed" and not self.crane_went_on(state):
            raise PlaceFailed(f"stroke {state}")
        self.release(self.hold)

    def approach(self, g):
        """SubTreeMoveAbove + SubTreePlaceApproach; False on early contact."""
        w, ev, T, A = self.w, self.ev, self.T, self.A
        if "slew-ideal" in self.levers:
            w.rail_slew(False)
        self.phase("transfer")
        self.tol = 0.05
        a2b = np.r_[A, A2B_TCP_Z - GRIP_Z]
        com = (self.told,) if self.crane else ()
        try:
            plan = self.mv.a2b(w.q, w.plant.dq[[4, 5]], a2b, self.tool_yaw, *com)
        except RuntimeError as why:  # PlanningError
            if not self.crane:
                raise
            raise PlaceFailed(f"planner: {why}") from why
        self.transfer(plan)
        self.phase("approach")
        if "slew-ideal" in self.levers:
            w.rail_slew(True)
        if not ev.get("retry"):
            self.move_in_jaws(A)
        off = np.zeros(2)
        z_wp = T[2] + 0.75
        if self.o.absolute_placement:
            off = -(radial(A).T @ g)  # FK + pickup offset, no in-air loop
            if self.in_hand is not None:  # the pickup's offset turns with the tool, as the tree carries it
                R = w.fk_tcp()[1]
                a = self.tool_yaw - np.arctan2(R[1, 1], R[0, 1])
                c, s = np.cos(a), np.sin(a)
                off = -(np.array([[c, -s], [s, c]]) @ (R @ self.in_hand[0])[:2])
        if self.descend(A + off, z_wp) is not None:
            return False
        within = self.o.absolute_placement
        if within:  # observe only, for the budget terms
            m0, pickup = w.t, self.in_hand
            meas = self.measure(self.block, 2.7)
            ev["passes"].append((m0, w.t, meas, A - meas[:2]))
            self.in_hand = pickup if pickup is not None else self.in_hand
        for k in range(1, 1 if within else 5):
            m0 = w.t
            meas = self.measure(self.block, 2.7)
            miss, ev["n_pass"] = A - meas[:2], k
            ev["passes"].append((m0, w.t, meas, miss.copy()))
            if z_wp - meas[2] >= HEIGHT_BAND:
                raise PlaceFailed("in-air height")
            if np.hypot(*miss) < self.within:
                within = True
                break
            off = off + miss / k
            if self.descend(A + off, z_wp, fine=True) is not None:
                return False
        if not within:
            m0 = w.t
            meas = self.measure(self.block, 2.7)
            ev["passes"].append((m0, w.t, meas, A - meas[:2]))
            if self.crane and z_wp - meas[2] >= HEIGHT_BAND:
                raise PlaceFailed("in-air height")
            if np.hypot(*(A - meas[:2])) >= (WITHIN if "two-reads" in self.change else self.within):
                raise PlaceFailed("in-air final miss")
        self.off = off
        ev["within"] = ev["passes"][-1]
        ev["wp_cmd"] = self.cmds[-1][1]
        return True

    def transfer(self, plan):
        """Loaded transfer and settle wait. mpc-transfer: horizons drive until the gate of WaitForMoveComplete, then controller off."""
        w, mpc, times, q, dq, eff = self.w, self.w.mpc, *plan
        move = {"t0": w.t, "settled": False, "why": "", "com": w.model.body_ipos[w.mount].copy(), "law": self.mv.plan.timing.s}
        self.ev.setdefault("transfers", []).append(move)
        try:
            if mpc is None:
                self.execute(plan)
                self.settle(0.05, 2.7)
            else:
                self.run(WAIT_S)
                w.controller(True)
                w.go(times, q[:, PLANNED], dq[:, PLANNED], eff[:, PLANNED])  # goal and end; the horizons are what the JTC plays
                mpc.start(w, self.told)
                self.calm(0.05, 2.7, w.track.end)
            move["settled"] = True
        except PlaceFailed as why:
            move["why"] = str(why)
            raise
        finally:
            move.update(end=w.track.end, t1=w.t)
            if mpc is not None:
                mpc.on, move["mpc"] = False, mpc.count
                w.controller(False)

    def pickup_offset(self):
        """Grasp offset at pickup, lidar - FK TCP, in the radial/tangential frame.

        g_lift: the same reading as one of the block in the jaws (field 'lift').
        """
        meas = self.measure(self.block, 2.7, ground=True)
        tcp = self.w.fk_tcp()[0][:2]
        g = radial(tcp) @ (meas[:2] - tcp)
        self.ev["g_lift"] = g + self.bias
        mode = getattr(self.o, "pickup_shift", None)
        misread = 1 - np.array(PICKUP_MOVES.get(mode, (1, 1)))
        if misread.any():
            g = g - misread * self.shift
        self.ev["g_pick"] = g
        if self.crane:  # s_log_8: the block in K8 as read here
            p, R = self.w.fk_tcp()
            if getattr(self.o, "detector", None):
                self.in_hand = R.T @ (meas[:3] - p), meas[3] - np.arctan2(R[1, 0], R[0, 0])
            self.told = R.T @ np.r_[radial(p[:2]).T @ g, meas[2] - p[2]] + self.w.tcp_in_k8
            if self.statics and "told_less_true_m" in self.statics:  # true load + the crane's error, radial / tangential
                d = R.T @ np.r_[radial(p[:2]).T @ self.told_error.normal(*self.statics["told_less_true_m"]), 0.0]
                self.told[:2] = (self.w.model.body_ipos[self.w.mount] + d)[:2]
            self.told[:2] = np.clip(self.told[:2], -COM_CLAMP, COM_CLAMP)
        return g

    def move_in_jaws(self, A):
        """`--pickup-shift motion | mixed`: the block moves by its part of the shift (at A)."""
        moves = PICKUP_MOVES.get(getattr(self.o, "pickup_shift", None), (0, 0))
        if any(moves):
            self.w.shift_in_jaws(radial(A).T @ (moves * self.shift))

    def entry(self):
        """SubTreePlaceEntry; returns a load-off state if a descent met something."""
        T, A, off, ev = self.T, self.A, self.off, self.ev
        ev["n_entries"] += 1
        self.tol = 0.02
        if "slew-ideal" in self.levers:  # after a high stop: again
            self.w.rail_slew(True)
        ev["steps"] = []
        z = T[2] + 0.35
        if (s := self.descend(A + off, z)) is not None:
            return s
        t0 = self.w.t
        if (s := self.descend(T[:2] + off, z, fine=True)) is not None:
            return s
        ev["steps"].append({"t0": t0, "t": self.w.t, "cmd": T[:2] + off, "meas": None})
        self.dz = T[:2] + off
        trim = "slew-trim" in self.levers
        again = "reread" in self.change or (self.near is not None and self.ref is not None)
        if np.hypot(*(A - T[:2])) < 0.01:  # course start or bridge: no face to hold
            if again and (s := self.once_more(z, off)) is not None:
                return s
            if trim:
                self.trim_slew()
            return None
        off_b = np.zeros(2)
        read = self.from_joints if self.crane and (not again or self.near is None) else lambda s: self.measure(self.block, s)
        for _ in range(2):
            m0 = self.w.t
            meas = read(2.7)
            ev["steps"][-1].update(meas=meas, tm=self.w.t, m0=m0)
            short = (T[:2] - meas[:2]) @ (T[:2] - A)
            refly = short > 0 and short**2 > REFLY**2 * np.sum((T[:2] - A) ** 2)
            if not refly or getattr(self.o, "day", "1118") == "1116":  # 11-16 tree: no re-fly
                break
            off_b = np.clip(off_b + 0.7 * (T[:2] - meas[:2]), -0.03, 0.03)
            t0 = self.w.t
            ev["n_refly"] += 1
            if (s := self.descend(T[:2] + off + off_b, z, fine=True)) is not None:
                return s
            ev["steps"].append(
                {"t0": t0, "t": self.w.t, "cmd": T[:2] + off + off_b, "meas": None}
            )
        if again and (s := self.once_more(z, off + off_b)) is not None:
            return s
        if trim:
            self.trim_slew()
        m0 = self.w.t
        meas = read(0.5)
        ev["steps"][-1].update(meas=meas, tm=self.w.t, m0=m0)
        self.dz = meas[:2] + off
        return None

    def once_more(self, z, off):
        """--change near-lidar, reread: read before the stroke, take the miss out, twice at most; against a face only beside it."""
        T, A = self.T[:2], self.A
        face = T - A
        free = np.eye(2) if np.hypot(*face) < 0.01 else np.eye(2) - np.outer(face, face) / (face @ face)
        for _ in range(2):
            m0 = self.w.t
            meas = self.measure(self.block, 0.5)
            self.ev["steps"][-1].update(meas=meas, tm=self.w.t, m0=m0)
            miss = free @ (T - meas[:2])
            if np.hypot(*miss) <= AGAIN:
                break
            off, t0 = off + miss, self.w.t
            if (s := self.descend(T + off, z, fine=True)) is not None:
                return s
            self.ev["steps"].append({"t0": t0, "t": self.w.t, "cmd": T + off, "meas": None})
        if free[0, 0] + free[1, 1] == 2.0:
            self.dz = T + off
        return None

    def crane_went_on(self, state):
        """--gate-as-field: the crane let the block go at this stroke, whatever the gate says here."""
        field = getattr(self.o, "gate_as_field", None)
        on = field is not None and state == "early" and field.get(self.slot) == len(self.ev["gate"])
        if on:
            self.ev["went_on"] = 1
        return on

    def stroke(self):
        """SubTreeTouchdownStroke: straight down to place_z - 0.20 until load-off."""
        T, q0 = self.T, self.w.q
        if self.drive is not None:  # --change hang-drive: block onto its slot, then down
            self.drive.on(T[:2], self.by_joints)
            self.run(6.0, lambda: self.drive.miss < 2e-3)
            self.settle(0.05, 0.5)
            q0 = self.mv._hung(self.w.q)
        traj = self.mv.grip(
            q0,
            np.r_[self.dz, T[2] - 0.20],
            self.tool_yaw,
            gt_descend,
            self.sd * TD_SCALE,
        )
        if traj is None:
            raise PlaceFailed("stroke IK")
        self.cmds.append((self.w.t, self.dz.copy()))
        self.ev["t_stroke"] = self.w.t
        watch = LoadOff(T[2], max_above=0.10, floor=0.25)
        self.w.slew_shut = "slew-shut" in self.levers
        state = self.execute(traj, watch, linger=10.0)
        self.w.slew_shut = False
        if self.drive is not None:
            self.drive.off()
        if getattr(self.o, "gate_as_field", None) is not None:
            self.ev["gate"].append(f"{state or 'timeout'} {1e3 * watch.lowest:.0f}")
        if state in ("landed", "early"):
            self.ev["t_lo"] = self.w.t
        return state or "timeout"

    def early_contact(self):
        """SubTreeEarlyContact: release on the spot when within 5 cm / 0.3 m, else fail."""
        self.ev["early"] += 1
        seq = release_seq(self.o)
        if seq:  # the descent's ForceFailure: Deactivate controller
            self.run(seq["off"])
            self.w.controller(False)
        meas = self.measure(self.block, 0.5)
        if np.hypot(*(self.T[:2] - meas[:2])) < 0.05 and abs(self.T[2] - meas[2]) < 0.3:
            self.ev["t_lo"] = self.w.t
            return self.release(landed=False)
        if seq and not self.crane:  # there execute() waits, then switches
            self.w.controller(True)  # SubTreeLift: Activate controller
        self.lift(loaded=True, off_after=seq is not None)
        raise PlaceFailed("early contact off target")

    def release(self, hold=(0.0, 0.0), landed=True):
        """SubTreeRelease; default: jaws open at once under the JTC hold, --release-seq: field order."""
        self.phase("release")
        if "slew-ideal" in self.levers:
            self.w.rail_slew(False)
        seq = release_seq(self.o)
        ramp = getattr(self.o, "release_ramp", None) if seq else None
        stiff = getattr(self.o, "hold_k_scale", None) if seq else None
        at = lambda key, dt=0.0: self.run(self.ev["t_lo"] + seq[key] + dt - self.w.t)  # noqa: E731
        if seq:
            if landed:  # the cancelled goal's hold until Deactivate controller
                at("off")
                self.w.controller(False)
            if stiff:  # controller off (early contact: already) .. Activate controller for the lift
                self.w.hold_k(stiff)
            at("act")
            self.w.controller(True)
            if ramp:  # --release-ramp: block free at free + A, its hold fades out by free + B
                at("free", ramp[0])
                self.leave()
                self.w.release(self.o.release_shift, hold, fade=ramp[1] - ramp[0])
            at("free")
        self.ev["t_release"] = self.w.t
        if not ramp:
            self.leave()
            self.w.release(self.o.release_shift, hold)
        if seq:
            at("end")
            self.w.controller(False)
            at("lift")
            if stiff:
                self.w.hold_k(None)
            self.w.controller(True)
        else:
            self.run(JAWS_S)
        self.lift(loaded=False, off_after=seq is not None)
        self.phase("refine")
        self.ev["refine"] = self.measure(self.block, 0.1)
        if self.place_of is not None:  # where the tool had it when the jaws opened; height read
            self.ev["refine"][[0, 1, 3]] = self.left[[0, 1, 3]]
        self.ev["truth"] = self.w.block_pose(self.block)
        self.ev["t_refine"] = self.w.t
        self.phase("done")




def load_off_rows(t, lo, n=5):
    """Rows of [lo - 0.05, lo + 0.05) on the 0.01 s tick grid: offsets -n..n-1 from the load-off row."""
    i = int(np.argmin(np.abs(t - lo)))
    return slice(i - n, i + n)


gt_descend, gt_lift = 1, 4  # grip_trajectory phases


def radial(xy):
    """Rows: radial and tangential unit vectors at K0 xy."""
    e = np.asarray(xy, float) / np.hypot(*xy)
    return np.array([e, [-e[1], e[0]]])


def budget(ev, log, T, yaw_t, A, u):
    """
    Return the field budget's terms (budget18.analyse) for one placement, measured and true.

    mm, mrad. Measured: lidar where the tree measured, rigid FK x the in-air grasp offset
    elsewhere.
    True: the simulated block over the same windows.
    """
    L = np.asarray(log)
    t = L[:, LOG["t"]]
    v = np.array([-u[1], u[0]])
    out = {
        k: ev[k]
        for k in ("n_pass", "n_refly", "n_entries", "n_rel", "n_abs", "early", "settle_timeouts", "retry")
        if k in ev
    }
    out["early_contacts"] = out.pop("early")
    if "trim" in ev:  # --lever slew-trim: tries before the stroke, slew off its goal before and after, time
        out["trim_before_mrad"], out["trim_after_mrad"] = (1e3 * ev["trim"][-1][k] for k in (0, 1))
        out["trim_s"] = sum(x[2] for x in ev["trim"])
    if "gate" in ev:  # --gate-as-field: verdict and height (mm over the target) of every stroke
        out["gate"], out["went_on"] = "; ".join(ev["gate"]), ev["went_on"]
    for k in ("g_pick", "g_lift", "pickup_shift"):
        if k in ev:
            out[f"{k}_radial_mm"], out[f"{k}_tangential_mm"] = 1e3 * ev[k]
    if ev["passes"]:  # field first_air: lidar - FK TCP at the first in-air pass
        m0, m1, meas, _ = ev["passes"][0]
        i, j = np.searchsorted(t, m0), np.searchsorted(t, m1)
        tcp = L[i : max(j, i + 1), LOG["tcp"]].mean(axis=0)[:2]
        out["g_first_radial_mm"], out["g_first_tangential_mm"] = 1e3 * (
            radial(tcp) @ (meas[:2] - tcp)
        )
    if "within" not in ev:
        return out

    def rows(t1, t2):
        i, j = np.searchsorted(t, t1), np.searchsorted(t, t2)
        return slice(i, max(j, i + 1))

    def mean(col, t1, t2):
        return L[rows(t1, t2), col].mean(axis=0)

    m0, m1, meas, _ = ev["within"]
    s = rows(m0, m1)
    Rt = L[s, LOG["R"]].reshape(-1, 3, 3)
    cap = np.mean([R.T @ (meas[:3] - p) for R, p in zip(Rt, L[s, LOG["tcp"]])], axis=0)

    def est(t1, t2, s=None):
        s = rows(t1, t2) if s is None else s
        R = L[s, LOG["R"]].reshape(-1, 3, 3)
        return (L[s, LOG["tcp"]] + R @ cap).mean(axis=0)[:2]

    def blk(t1, t2):
        return mean(LOG["block"], t1, t2)[:2]

    def put(name, x):
        out[f"{name}_along_mm"], out[f"{name}_cross_mm"] = 1e3 * (x @ u), 1e3 * (x @ v)

    tcp_wp, cmd_wp, blk_wp = mean(LOG["tcp"], m0, m1)[:2], ev["wp_cmd"], meas[:2]
    b, b_t = meas[:2] - A, blk(m0, m1) - A
    put("b", b)
    put("b_true", b_t)
    out["yaw_inhand_mrad"] = 1e3 * wrap(
        meas[3] - np.arctan2(Rt[-1][1, 0], Rt[-1][0, 0]), np.pi
    )

    def split(step):
        tm = step.get("tm", step["t"])
        P = step["meas"][:2] if step["meas"] is not None else est(tm - 0.5, tm)
        tcp = mean(LOG["tcp"], tm - 0.6, tm)[:2]
        c = P - (T[:2] + b)
        sh = (tcp - step["cmd"]) - (tcp_wp - cmd_wp)
        hg = (P - tcp) - (blk_wp - tcp_wp)
        return P, tm, {"c": c, "c_short": sh, "c_hang": hg, "c_cmd": c - sh - hg}

    steps = ev["steps"]
    if steps:
        for k, x in split(steps[0])[2].items():
            put(f"{k}_first", x)
        P, tm, terms = split(steps[-1])
        for k, x in terms.items():
            put(k, x)
        P_t = blk(tm - 0.5, tm)
        put("c_true", P_t - (T[:2] + b_t))
        q, q_ref = L[:, LOG["q"]], L[:, LOG["q_ref"]]
        i = min(np.searchsorted(t, steps[-1]["t"]), len(t) - 1)
        out["slew_err_end_b_mrad"] = 1e3 * (q[i, 0] - q_ref[i, 0])
    if "t_lo" in ev and steps:
        lo = ev["t_lo"]
        Ppre, Ppre_t = est(lo - 3, lo - 1), blk(lo - 3, lo - 1)
        put("d", Ppre - P)
        put("d_true", Ppre_t - P_t)
        j = np.searchsorted(t, lo - 1)
        out["slew_err_before_lo_mrad"] = 1e3 * (q[j, 0] - q_ref[j, 0])
        Plo = est(None, None, load_off_rows(t, lo))
        put("e_td", Plo - Ppre)
        if "refine" in ev:
            R, Rtrue = ev["refine"], ev["truth"]
            put("e_lidar", R[:2] - Plo)
            put("e", R[:2] - Ppre)
            put("e_true", Rtrue[:2] - Ppre_t)
            put("f", R[:2] - T[:2])
            put("f_true", Rtrue[:2] - T[:2])
            out["f_z_mm"], out["f_z_true_mm"] = (
                1e3 * (R[2] - T[2]),
                1e3 * (Rtrue[2] - T[2]),
            )
            out["yaw_f_mrad"] = 1e3 * wrap(R[3] - yaw_t, np.pi)
            out["yaw_f_true_mrad"] = 1e3 * wrap(Rtrue[3] - yaw_t, np.pi)
    marks = ev["phases"]
    for (name, a), (_, b_) in zip(marks[:-1], marks[1:]):
        out[f"t_{name}_s"] = out.get(f"t_{name}_s", 0.0) + b_ - a
    out["t_cycle_s"] = ev["t1"] - ev["t0"]
    return out
