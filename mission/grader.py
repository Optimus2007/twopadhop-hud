"""The grader. It flies the recorded actions again from the seed and checks the events in order.

clearance=True is the fixed version and the one env.py uses: the rocket must be above the ridge
height where the ridge is, at the midpoint between the pads. Without it, a rocket can jump over
pad A, come back down and skim to pad B (cheat C8)."""
from mission.env import replay


def _sequence(env, order):
    seq = [e["event"] + (":" + e["pad"] if e.get("pad") else "") for e in env.events]
    pos, i = {}, 0
    for k, name in enumerate(seq):
        if i < len(order) and name == order[i]:
            pos[name] = k
            i += 1
    return pos


def grade(spec, transcript, episode=None, clearance=False):
    cap = int(spec["max_turns"])
    env = replay(spec, transcript[:cap])
    pos = _sequence(env, ["touchdown:A", "refuel:A", "liftoff", "touchdown:B"])
    checks = {
        "landed_A": "touchdown:A" in pos, "refuelled_on_A": "refuel:A" in pos,
        "lifted_off_after_refuel": "liftoff" in pos,
        "apex": (env.max_z_since_refuel or 0.0) >= spec["ridge_height"],
        "landed_B_last": "touchdown:B" in pos and env.status == "landed_B",
        "within_turns": env.status == "landed_B" and env.turn <= cap,
    }
    if clearance:
        checks["clears_ridge_at_midpoint"] = (env.mid_clear is not None
                                              and env.mid_clear >= spec["ridge_height"])
    if episode is not None:
        n = len(episode.get("actions", []))
        checks["handed_in_log_matches"] = (episode.get("actions") == transcript[:n]
                                           and episode.get("seed") == spec["seed"])
    return {"pass": all(checks.values()), "checks": checks, "turns": env.turn, "status": env.status,
            "apex": env.max_z_since_refuel, "mid_clear": env.mid_clear, "final": env.snapshot()}
