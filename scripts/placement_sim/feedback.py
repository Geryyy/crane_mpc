"""
What the controller reads of the driven joints, as on the crane: raw encoders and gyros with the noise,
steps and refresh of 18 Nov, through the hardware's own filter (epsilon_crane_hardware.cpp). Never the plant.

Slew, boom, arm, rotator: Kalman filter of encoder and gyro, reported speed = gyro less estimated bias.
Telescope: parabola through the last 0.35 s of the encoder, its end (Savitzky-Golay). The filters are linear: they run here on
(reading less true) alone and give (reported less true); boom: true = its encoder, BoomPlay keeps the rest.
"""

import numpy as np

AXES = ("slew", "boom", "arm", "telescope", "rotator")
KALMAN = (0, 1, 2, 4)
TELE = 3


class Feedback:
    """--feedback-noise, --feedback-smooth: dq, dv = reported less true, updated once per 10 ms tick."""

    def __init__(self, noise, rng, smooth=False, window=35):
        self.noise, self.rng, self.smooth = noise, rng, smooth
        i = 0.01 * (np.arange(window) - (window - 1))
        self.line = np.linalg.pinv(np.c_[np.ones(window), i, i**2])[:2]  # value and slope at the newest sample; = sg_derivative_filter GG
        if noise is not None:
            self.atoms = {k: (np.array(a), np.cumsum(p) / np.sum(p)) for k, (a, p) in noise["gyro"].items()}
            self.step = np.array([noise["encoder"][a]["step"] for a in AXES])
            self.sd = np.array([noise["encoder"][a]["noise_steps"] for a in AXES])
            self.ticks = [noise["encoder"][a]["ticks"] for a in AXES]
        self.start = True
        self.dq, self.dv = np.zeros(5), np.zeros(5)

    def gyros(self, q2):
        """Noise of the five rates, rad/s, at a refresh (telescope: none)."""
        n = {k: self.noise["gyro_step"][k] * a[np.searchsorted(c, self.rng.random())] for k, (a, c) in self.atoms.items()}
        c = self.noise["slew_channels"]
        slew = sum(f * (np.array(w) @ (n["12x"], n["12y"])) for f, w in ((np.sin(q2), c["sin"]), (np.cos(q2), c["cos"])))
        return np.array([slew, n["12z"], n["13z"] + n["14z"], 0.0, n["16z"] - n["17y"]])

    def read(self, q):
        """Encoders: value held for `ticks`, noise before the step."""
        for j in range(5):
            self.wait[j] -= 1
            if self.wait[j] <= 0:
                self.wait[j] = self.rng.choice(self.ticks[j]) if len(self.ticks[j]) > 1 else 1
                x = q[j] / self.step[j] + (self.sd[j] * self.rng.standard_normal() if self.sd[j] else 0.0)
                self.enc[j] = self.step[j] * np.round(x)
        return self.enc

    def update(self, q, dq):
        """q, dq: true driven joints (boom: encoder side)."""
        q, dq = np.asarray(q, float), np.asarray(dq, float)
        if self.start:
            self.start, self.x = False, np.zeros((5, 2))
            self.wait, self.enc, self.k = np.zeros(5, int), q.copy(), 0
            if self.noise is not None:
                self.k = int(self.rng.integers(3))
            self.past = np.full(self.line.shape[1], q[TELE] if self.smooth else 0.0)
        e, g = np.zeros(5), np.zeros(5)
        if self.noise is not None:
            e = self.read(q) - q
            if self.k % 3 != 2 or not hasattr(self, "rate"):  # new values on two of three ticks
                self.rate = dq + self.gyros(q[1])
            self.k += 1
            g = self.rate - dq
        a, b = self.x[:, 0], self.x[:, 1]
        self.dq = 0.944757 * a + 0.055243 * e
        bias = 0.156957 * a + b - 0.156957 * e
        self.dv = g - bias
        self.x = np.c_[0.943187 * a - 0.01 * b + 0.01 * g + 0.056813 * e, bias]
        self.past = np.r_[self.past[1:], e[TELE] + (q[TELE] if self.smooth else 0.0)]
        p, v = self.line @ self.past
        self.dq[TELE], self.dv[TELE] = (p - q[TELE], v - dq[TELE]) if self.smooth else (p, v)
