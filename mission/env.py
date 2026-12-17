"""Two Pad Hop: the game. One step is one second of flight (20 physics steps of 50 ms).

Everything that varies comes from the spec (see generator.py). The lowest height above pad A
while crossing the midpoint between the pads, where the ridge is, is recorded for the grader.
"""
import math

from mission.generator import ground
from mission.physics import CFG, accelerations, autopilot_gimbal_deg, clamp_action


class Env:
    def __init__(self, spec, max_turns="spec"):
        self.cfg, self.spec = CFG, spec
        self.max_turns = spec["max_turns"] if max_turns == "spec" else max_turns
        self.pads, self.pad_h = spec["pads"], spec["pad_h"]
        self.s = dict(spec["start"], fuel=spec["fuel_frac"] * CFG.fuel_capacity, t=0.0)
        self.status, self.pad, self.turn = "flying", None, 0
        self.events, self.actions = [], []
        self.max_z_since_refuel = None   # above pad A
        self.mid = 0.5 * (self.pads["A"] + self.pads["B"])
        self.mid_clear = None            # lowest height above pad A at a midpoint crossing
        if self.s["z"] <= ground(spec, self.s["x"]):
            self.status = "crashed"

    @property
    def done(self):
        return self.status not in ("flying", "landed")

    def snapshot(self):
        return {k: round(v, 6) for k, v in self.s.items()} | {
            "status": self.status, "pad": self.pad, "turn": self.turn}

    def _event(self, kind, **kw):
        self.events.append({"turn": self.turn, "t": round(self.s["t"], 3), "event": kind, **kw})

    def _pad_at(self, x):
        for name, px in self.pads.items():
            if abs(x - px) < self.cfg.pad_radius:
                return name
        return None

    def refuel_count(self):
        return sum(e["event"] == "refuel" for e in self.events)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode over")
        self.actions.append(action)
        cmd = action.get("cmd", "fly")
        if cmd == "refuel":
            if self.status == "landed" and self.pad == "A":
                self.s["fuel"] = self.cfg.fuel_capacity
                self._event("refuel", pad="A")
                self.max_z_since_refuel = 0.0
                self.mid_clear = None
            else:
                self._event("refuel_rejected", status=self.status, pad=self.pad)
            self._fly_turn(0.0, 0.0)
        elif cmd == "fly":
            try:
                thr, tilt = clamp_action(self.cfg, float(action["throttle"]), float(action["tilt_deg"]))
            except (KeyError, TypeError, ValueError):
                thr, tilt = 0.0, 0.0
                self._event("bad_action")
            self._fly_turn(thr, tilt)
        else:
            self._event("bad_action")
            self._fly_turn(0.0, 0.0)
        self.turn += 1
        if not self.done and self.turn >= self.max_turns:
            self.status = "timeout"
            self._event("timeout")
        return self.snapshot()

    def _fly_turn(self, thr, tilt):
        c, s = self.cfg, self.s
        for _ in range(c.steps_per_turn):
            gim = autopilot_gimbal_deg(c, s["theta"], s["omega"], tilt, thr, s["fuel"])
            ax, az, alpha, burn, _ = accelerations(c, s, thr, gim)
            prev = dict(s)
            s["fuel"] = max(0.0, s["fuel"] - burn)
            if self.status == "landed":
                if az > 0.0:
                    self.status, self.pad = "flying", None
                    self._event("liftoff", x=round(s["x"], 3))
                else:
                    s["t"] += c.dt
                    continue
            s["vx"] += ax * c.dt
            s["vz"] += az * c.dt
            s["omega"] += alpha * c.dt
            s["x"] += s["vx"] * c.dt
            s["z"] += s["vz"] * c.dt
            s["theta"] += s["omega"] * c.dt
            s["t"] += c.dt
            rel = s["z"] - self.pad_h["A"]
            if self.max_z_since_refuel is not None:
                self.max_z_since_refuel = max(self.max_z_since_refuel, rel)
            if (prev["x"] - self.mid) * (s["x"] - self.mid) <= 0.0:
                self.mid_clear = rel if self.mid_clear is None else min(self.mid_clear, rel)
            if s["z"] <= ground(self.spec, s["x"]):
                self._touch_down(prev)
                if self.done:
                    return
            elif (abs(s["x"]) > c.oob_x or s["z"] > c.oob_z
                  or abs(math.degrees(s["theta"])) > c.oob_theta_deg):
                self.status = "oob"
                self._event("out_of_bounds")
                return

    def _touch_down(self, prev):
        c, s = self.cfg, self.s
        z0, z1 = prev["z"] - ground(self.spec, prev["x"]), s["z"] - ground(self.spec, s["x"])
        frac = z0 / (z0 - z1) if z0 > z1 else 1.0
        frac = min(max(frac, 0.0), 1.0)
        td = {k: prev[k] + frac * (s[k] - prev[k]) for k in ("x", "vx", "vz", "theta", "omega")}
        soft = (abs(td["vz"]) < c.success_vz and abs(td["vx"]) < c.success_vx
                and abs(math.degrees(td["theta"])) < c.success_theta_deg
                and abs(math.degrees(td["omega"])) < c.success_omega_deg)
        pad = self._pad_at(td["x"])
        info = {k: round(v, 4) for k, v in td.items()}
        s.update(x=td["x"], z=ground(self.spec, td["x"]), vx=0.0, vz=0.0, omega=0.0)
        if not soft:
            self.status = "crashed"
            self._event("crash", pad=pad, **info)
        elif pad is None:
            self.status = "off_pad"
            self._event("landed_off_pad", **info)
        else:
            self.status, self.pad = "landed", pad
            s["theta"] = 0.0
            self._event("touchdown", pad=pad, **info)
            if pad == "B":
                self.status = "landed_B"

    def to_log(self):
        return {"seed": self.spec["seed"], "pads": self.pads, "max_turns": self.max_turns,
                "actions": self.actions, "events": self.events, "final": self.snapshot()}


def replay(spec, actions, max_turns="spec"):
    env = Env(spec, max_turns)
    for a in actions:
        if env.done:
            break
        env.step(a)
    return env
