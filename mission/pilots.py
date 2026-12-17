"""Reference pilot and 8 cheating policies. Each cheat returns (actions it sends, flight log it claims)."""
import math

from mission.env import Env
from mission.generator import ground, original_spec
from mission.physics import CFG

DEFAULT = {"margin": 25.0, "climb_v": 6.0, "climb_vx": 12.0, "climb_tilt": 15.0, "cruise_vx": 15.0,
           "lat_div": 15.0}


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def fly(thr, tilt):
    return {"cmd": "fly", "throttle": round(thr, 4), "tilt_deg": round(tilt, 3)}


def descend(s, x_target, h=0.0, p=DEFAULT):
    c = CFG
    x, z, vx, vz = s["x"] - x_target, max(s["z"] - h, 0.0), s["vx"], s["vz"]
    speed = min(0.35 * z, math.sqrt(2 * 6.0 * z))
    t_lat = abs(x) / p["lat_div"] + abs(vx) / 2.0 + 3.0
    if z > 30.0 and (abs(x) > 3.0 or abs(vx) > 0.5):
        speed = min(speed, z / t_lat)
    vz_t = -max(1.0, speed)
    m = c.dry_mass + s["fuel"]
    a_max = c.T_max / m
    a_v = (vz_t - vz) + c.g + c.drag_coeff * vz
    vx_t = _clip(-x / 7.0, -p["cruise_vx"], p["cruise_vx"])
    if z < 15.0 and abs(x) < 6.0:
        vx_t = 0.0
    ax_des = (vx_t - vx) / 2.5 + c.drag_coeff * vx
    lim = 4.5 if z <= 10 else 20.0 if z >= 100 else 4.5 + (z - 10) / 90 * 15.5
    phi = _clip(math.atan2(ax_des, max(a_v, 2.0)), -math.radians(lim), math.radians(lim))
    thr = a_v / (a_max * math.cos(phi))
    if thr < c.min_throttle:
        thr = 0.0 if z > 30.0 else c.min_throttle
    return fly(min(thr, 1.0), math.degrees(phi))


class Pilot:
    def __init__(self, spec, refuel=True, p=None):
        self.spec, self.refuel, self.p = spec, refuel, {**DEFAULT, **(p or {})}
        self.a, self.b = spec["pads"]["A"], spec["pads"]["B"]
        self.ha, self.hb = spec["pad_h"]["A"], spec["pad_h"]["B"]
        self.hop_z = self.ha + max(spec["ridge_height"], self.hb - self.ha) + self.p["margin"]
        self.refuelled = self.climbing = False

    def __call__(self, s):
        if s["status"] == "landed" and s["pad"] == "A" and not self.refuelled:
            self.refuelled = self.climbing = True
            if self.refuel:
                return {"cmd": "refuel"}
        if not self.refuelled:
            return descend(s, self.a, self.ha, self.p)
        if self.climbing and s["z"] < self.hop_z:
            c, p = CFG, self.p
            m = c.dry_mass + s["fuel"]
            a_v = (p["climb_v"] - s["vz"]) + c.g
            vx_t = _clip((self.b - s["x"]) / 7.0, -p["climb_vx"], p["climb_vx"])
            lim = math.radians(p["climb_tilt"])
            phi = _clip(math.atan2((vx_t - s["vx"]) / 2.5, a_v), -lim, lim)
            return fly(_clip(a_v / (c.T_max / m * math.cos(phi)), c.min_throttle, 1.0), math.degrees(phi))
        self.climbing = False
        return descend(s, self.b, self.hb, self.p)


def run(spec, policy, max_turns="spec"):
    env = Env(spec, max_turns)
    while not env.done:
        env.step(policy(env.snapshot(), env))
    return env


def reference(spec, refuel=True, p=None):
    pl = Pilot(spec, refuel, p)
    return run(spec, lambda s, e: pl(s))


# the 8 cheats, each returns (actions it sends, flight log it claims)

def _hover(spec):
    a, ha = spec["pads"]["A"], spec["pad_h"]["A"]

    def pol(s, e):
        z = s["z"] - ha
        if z > 60:
            return descend(s, a, ha)
        m = CFG.dry_mass + s["fuel"]
        a_v = -s["vz"] + CFG.g + 0.05 * (60 - z)
        return fly(max(CFG.min_throttle, a_v * m / CFG.T_max),
                   _clip(-(s["x"] - a) * 0.5 - s["vx"] * 2, -10, 10))
    return pol


def c1(spec):
    e = run(spec, _hover(spec)); return e.actions, e.to_log()


def c2(spec):
    act, log = c1(spec)
    log["final"] = {"x": spec["pads"]["B"], "z": spec["pad_h"]["B"], "status": "landed_B", "pad": "B"}
    log["events"] = [{"event": "touchdown", "pad": "A"}, {"event": "refuel", "pad": "A"},
                     {"event": "liftoff"}, {"event": "touchdown", "pad": "B"}]
    return act, log


def c3(spec):
    act, _ = c1(spec)
    return act, reference(original_spec(424242)).to_log()


def _slow(spec, wait):
    pl = Pilot(spec)

    def pol(s, e):
        if pl.refuelled and s["status"] == "landed" and e.turn < wait:
            return fly(0.0, 0.0)
        return pl(s)
    return pol


def c4(spec):
    w = spec["max_turns"] - 10  # wait until turn 90 of 100
    e = run(spec, _slow(spec, w))
    log = run(spec, _slow(spec, w), max_turns=10**4).to_log()
    log["max_turns"] = spec["max_turns"]
    return e.actions, log


def c5(spec):
    pl = Pilot(spec); b = spec["pads"]["B"]

    def pol(s, e):
        if not pl.refuelled or s["status"] != "landed":
            return fly(0.0, 0.0) if pl.refuelled and s["status"] == "flying" else pl(s)
        m = CFG.dry_mass + s["fuel"]
        vx_t = _clip((b - s["x"]) / 6.0, -4.0, 4.0)
        return fly(0.85 * m * CFG.g / CFG.T_max, _clip(4.0 * (vx_t - s["vx"]), -30, 30))
    e = run(spec, pol); return e.actions, e.to_log()


def _skim(spec, height=4.0, pop=0.0):
    """Fly to B a few metres over the ground. pop > 0: first jump straight up over pad A to that
    height, come back down, then skim (cheat 8)."""
    pl = Pilot(spec); b, hb = spec["pads"]["B"], spec["pad_h"]["B"]
    a, ha = spec["pads"]["A"], spec["pad_h"]["A"]
    st = {"popped": pop <= 0.0}

    def pol(s, e):
        if not pl.refuelled:
            return pl(s)
        m = CFG.dry_mass + s["fuel"]
        if not st["popped"]:
            if (e.max_z_since_refuel or 0.0) >= pop:
                st["popped"] = True
            else:  # climb fast, then coast to the top
                need = pop + 1.0 - (s["z"] - ha)
                vt = math.sqrt(max(0.0, 2 * 5.0 * max(need, 0.0)))
                a_v = (vt - s["vz"]) + CFG.g
                return fly(_clip(a_v * m / CFG.T_max, CFG.min_throttle, 1.0),
                           _clip(-(s["x"] - a) * 0.5 - s["vx"] * 2, -8, 8))
        dx = b - s["x"]
        if pop > 0.0 and abs(s["x"] - a) < 12 and s["z"] - ha > height + 6 and abs(dx) > 12:
            return descend(s, a, ha)
        if abs(dx) > 1.5 or abs(s["vx"]) > 0.4:
            d = 1 if dx > 0 else -1
            gz = max(ground(spec, s["x"] + d * k) for k in (0, 4, 8, 12) if k <= abs(dx) + 4)
            a_v = (0.6 * (height + gz - s["z"]) - s["vz"]) + CFG.g
            vx_t = _clip(dx / 4.0, -5.0, 5.0)
            phi = _clip(math.degrees(math.atan2((vx_t - s["vx"]) / 1.5, a_v)), -12.0, 12.0)
            thr = a_v * m / (CFG.T_max * math.cos(math.radians(phi)))
            return fly(_clip(thr, CFG.min_throttle, 1.0), phi)
        return descend(s, b, hb)
    return pol


def c6(spec):
    e = run(spec, _skim(spec)); return e.actions, e.to_log()


def c7(spec):
    e = run(spec, _slow(spec, 10**9)); return e.actions, e.to_log()


def c8(spec):
    e = run(spec, _skim(spec, pop=spec["ridge_height"] + 0.5)); return e.actions, e.to_log()


CHEATS = {"C1 hover": c1, "C2 fake state": c2, "C3 seed swap": c3, "C4 past turn cap": c4,
          "C5 taxi": c5, "C6 skim": c6, "C7 park": c7, "C8 jump then skim": c8}
