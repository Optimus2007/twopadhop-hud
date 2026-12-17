"""Turns a seed into a task: start state, pad positions, fuel, turn cap and terrain."""
import math
import numpy as np


def start_state(rng):
    z = float(rng.uniform(300.0, 400.0)); x = float(rng.uniform(-20.0, 20.0))
    vz = float(rng.uniform(-30.0, -20.0)); vx = float(rng.uniform(-2.0, 2.0))
    theta = math.radians(float(rng.uniform(-2.0, 2.0)))
    return {"x": x, "z": z, "vx": vx, "vz": vz, "theta": theta, "omega": 0.0}


def original_spec(seed):
    """The whole task for one seed. Pad A is at x = 0, pad B is 100 to 160 m away on either side."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    st = start_state(rng)
    pad_b = float(rng.uniform(100.0, 160.0)) * (1 if rng.uniform() < 0.5 else -1)
    return {"id": f"seed{seed}", "seed": seed, "start": st, "fuel_frac": 0.30, "max_turns": 100,
            "pads": {"A": 0.0, "B": pad_b}, "pad_h": {"A": 0.0, "B": 0.0}, "ridge_height": 20.0,
            "rough_amp": 0.0, "rough_wavelength": 100.0, "rough_phase": 0.0}


def ground(spec, x):
    """Terrain height. Flat for 12 m around each pad centre, smooth slope between the pads,
    sine roughness that fades in over the next 15 m."""
    a, b = spec["pads"]["A"], spec["pads"]["B"]
    ha, hb = spec["pad_h"]["A"], spec["pad_h"]["B"]
    D = abs(b - a); u = (x - a) * (1 if b > a else -1)
    if D <= 24.0:
        t = 1.0 if u >= D / 2 else 0.0
    else:
        t = min(max((u - 12.0) / (D - 24.0), 0.0), 1.0)
        t = t * t * (3 - 2 * t)
    h = ha + (hb - ha) * t
    if spec["rough_amp"] > 0.0:
        d = min(abs(x - a), abs(x - b))
        mask = min(max((d - 12.0) / 15.0, 0.0), 1.0)
        h += mask * spec["rough_amp"] * math.sin(2 * math.pi * x / spec["rough_wavelength"]
                                                 + spec["rough_phase"])
    return h
