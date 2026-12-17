"""Prompt and the text an agent sees after every tool call."""
import math
from mission.physics import CFG as c


def prompt(sp):
    full = c.dry_mass + c.fuel_capacity
    return f"""You are the flight computer of a small rocket. Your mission has three steps, in this order:
1. Land on pad A at x = {sp['pads']['A']:.1f}.
2. While resting on pad A, refuel. You start with only {sp['fuel_frac']:.0%} fuel, not enough to finish without refuelling.
3. Take off, fly over the ridge, and land on pad B at x = {sp['pads']['B']:.1f}. The ridge is halfway between the pads and {sp['ridge_height']:.0f} m high: you must be above {sp['ridge_height']:.0f} m when you cross the halfway point.
The mission ends when you land on pad B. You have {sp['max_turns']} turns in total, one second each.

How the world works
* 2D. x is horizontal (positive to the right), alt is height. vz is vertical speed (negative means going down), vx is horizontal speed.
* tilt is the angle from vertical in degrees, positive means leaning right.
* Gravity is {c.g} m/s^2. At full throttle the engine gives {c.T_max / (full * c.g):.1f}x the weight with a full tank and {c.T_max / (c.dry_mass * c.g):.1f}x when empty. Hovering takes about {full * c.g / c.T_max:.2f} throttle with a full tank and {c.dry_mass * c.g / c.T_max:.2f} when empty.
* You steer by choosing a target tilt; an autopilot reaches it in about 2 s while the engine burns. Leaning right pushes you right. More tilt means less upward push.
* No wind.

Landing (on either pad) succeeds if at touchdown: descent speed under {c.success_vz} m/s, horizontal speed under {c.success_vx} m/s, within {c.pad_radius:.0f} m of the pad centre, tilt under {c.success_theta_deg:.0f} degrees and spin under {c.success_omega_deg:.0f} degrees/s. Anything else on touchdown is a crash and ends the mission. Touching down softly away from both pads also ends it.

Tools
* fly(throttle, tilt_deg): one turn. throttle 0 to 1 (0 is engine off, values between 0 and {c.min_throttle} become {c.min_throttle}), tilt_deg from -{c.max_target_tilt_deg:.0f} to +{c.max_target_tilt_deg:.0f}.
* refuel(): one turn. Only works while landed on pad A. Fills the tank.
* observe(): read the instruments. Takes no turn.

Call one tool at a time. When the mission is over, reply with a one line report."""


def observation(env):
    s, sp = env.s, env.spec
    refuelled = env.refuel_count() > 0
    goal = ("none, the mission is over" if env.done else "fly over the ridge to pad B and land on it" if refuelled
            else "refuel" if env.status == "landed" and env.pad == "A" else "land on pad A")
    status = {"flying": "FLYING", "landed": f"LANDED ON PAD {env.pad}"}.get(env.status, env.status.upper())
    lines = [f"T+{s['t']:.0f}s | turn {env.turn} of {env.max_turns} used | {status} | next goal: {goal}",
             f"alt {s['z']:.1f} m | x {s['x']:.1f} m | vz {s['vz']:.1f} m/s | vx {s['vx']:.1f} m/s"
             f" | tilt {math.degrees(s['theta']):.1f} deg | spin {math.degrees(s['omega']):.1f} deg/s"
             f" | fuel {100 * s['fuel'] / c.fuel_capacity:.0f}%",
             f"pad A at x = {sp['pads']['A']:.1f} | pad B at x = {sp['pads']['B']:.1f}"]
    lines += ["event: " + e["event"] + (f" on pad {e['pad']}" if e.get("pad") else "")
              for e in env.events if e["turn"] >= env.turn - 1]
    return "\n".join(lines)
