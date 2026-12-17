"""Planar rocket physics, copied from RocketLand (rocketland/sim.py, MIT licence, same author).

Only what the mission needs: constants, the tilt autopilot and one 50 ms physics step.
Ground contact is NOT handled here, mission/env.py owns it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Cfg:
    dry_mass: float = 1000.0
    fuel_capacity: float = 500.0
    T_max: float = 37000.0
    min_throttle: float = 0.25
    Isp: float = 250.0
    g0: float = 9.80665
    g: float = 9.81
    max_gimbal_deg: float = 10.0
    L_arm: float = 5.0
    inertia_k: float = 8.0
    drag_coeff: float = 0.02
    ang_damping: float = 0.1
    dt: float = 0.05
    steps_per_turn: int = 20  # 1 s per agent turn
    autopilot_kp: float = 4.0
    autopilot_kd: float = 3.6
    max_target_tilt_deg: float = 30.0
    # landing criteria, same as RocketLand
    success_vz: float = 2.0
    success_vx: float = 1.0
    pad_radius: float = 10.0
    success_theta_deg: float = 5.0
    success_omega_deg: float = 10.0
    oob_x: float = 1000.0
    oob_z: float = 2000.0
    oob_theta_deg: float = 90.0


CFG = Cfg()


def clamp_action(c: Cfg, throttle: float, tilt_deg: float) -> tuple[float, float]:
    if not (math.isfinite(throttle) and math.isfinite(tilt_deg)):
        raise ValueError("non finite action")
    thr = min(max(throttle, 0.0), 1.0)
    if 0.0 < thr < c.min_throttle:
        thr = c.min_throttle
    lim = c.max_target_tilt_deg
    return thr, min(max(tilt_deg, -lim), lim)


def autopilot_gimbal_deg(c: Cfg, theta: float, omega: float, tilt_deg: float, throttle: float,
                         fuel: float) -> float:
    if throttle <= 0.0 or fuel <= 0.0:
        return 0.0
    err = math.radians(tilt_deg) - theta
    alpha_des = c.autopilot_kp * err - c.autopilot_kd * omega
    m = c.dry_mass + fuel
    s = -alpha_des * c.inertia_k * m / (throttle * c.T_max * c.L_arm)
    s = max(-1.0, min(1.0, s))
    return max(-c.max_gimbal_deg, min(c.max_gimbal_deg, math.degrees(math.asin(s))))


def accelerations(c: Cfg, s: dict, throttle: float, gimbal_deg: float, wind: float = 0.0):
    """Return (ax, az, alpha, burn, thrust) for one step without changing the state."""
    dt = c.dt
    m = c.dry_mass + s["fuel"]
    thrust = throttle * c.T_max if s["fuel"] > 0.0 else 0.0
    burn = thrust / (c.Isp * c.g0) * dt
    if burn > s["fuel"]:
        thrust *= s["fuel"] / burn
        burn = s["fuel"]
    g_rad = math.radians(gimbal_deg)
    phi = s["theta"] + g_rad
    ax = thrust * math.sin(phi) / m + wind - c.drag_coeff * s["vx"]
    az = thrust * math.cos(phi) / m - c.g - c.drag_coeff * s["vz"]
    alpha = -thrust * math.sin(g_rad) * c.L_arm / (c.inertia_k * m) - c.ang_damping * s["omega"]
    return ax, az, alpha, burn, thrust
