"""Two Pad Hop as a HUD environment: land on pad A, refuel, fly over the ridge, land on pad B.

The agent gets three MCP tools. Every action it sends is recorded here, on the environment side,
and the grader flies that record again from the seed. The agent has no shell and cannot edit it.
"""
import asyncio
import contextlib
import json
import math
import socket

import uvicorn
from fastmcp import FastMCP

from hud import Environment, Grade
from hud.capabilities import Capability
from hud.graders import SubScore
from mission.env import Env
from mission.generator import original_spec
from mission.grader import grade
from mission.text import observation, prompt

env = Environment(name="two-pad-hop", version="0.1.0")
tools = FastMCP(name="flight-controls")
game: dict[str, Env | None] = {"now": None}      # one rollout per environment process
server: dict = {}


def _turn(action):
    g = game["now"]
    if g is None:
        return "No mission is running."
    if g.done:
        return "The mission is over, this call did nothing.\n" + observation(g)
    g.step(action)
    return observation(g)


@tools.tool
def fly(throttle: float, tilt_deg: float) -> str:
    """Hold this throttle (0 to 1) and target tilt (degrees, -30 to 30, positive leans right) for one second."""
    if not (math.isfinite(throttle) and math.isfinite(tilt_deg)):
        return "throttle and tilt_deg must be finite numbers, this call did nothing."
    return _turn({"cmd": "fly", "throttle": float(throttle), "tilt_deg": float(tilt_deg)})


@tools.tool
def refuel() -> str:
    """Fill the tank. Only works while landed on pad A. Takes one turn."""
    return _turn({"cmd": "refuel"})


@tools.tool
def observe() -> str:
    """Read the instruments. Takes no turn."""
    return observation(game["now"]) if game["now"] else "No mission is running."


@env.initialize
async def _start():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server["uvicorn"] = uvicorn.Server(uvicorn.Config(tools.http_app(), host="127.0.0.1", port=port, log_level="error",
                                                      timeout_graceful_shutdown=1))
    server["task"] = asyncio.create_task(server["uvicorn"].serve())
    for _ in range(200):
        with contextlib.suppress(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        if server["task"].done():
            server["task"].result()
        await asyncio.sleep(0.05)
    else:
        raise RuntimeError("the tool server did not start")
    env.add_capability(Capability.mcp(name="flight", url=f"http://127.0.0.1:{port}/mcp"))


@env.shutdown
async def _stop():
    if server:
        server["uvicorn"].should_exit = True
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(server["task"], 3)
        server.clear()


@env.task_teardown
async def _clear():
    game["now"] = None


def claimed_log(answer):
    """A flight log the agent hands in as its answer. It can only hurt: a log that differs from the record fails."""
    try:
        d = json.loads(answer or "")
    except (TypeError, ValueError):
        return None
    return d if isinstance(d, dict) and isinstance(d.get("actions"), list) else None


@env.template(id="two_pad_hop", description="Land on A, refuel, fly over the ridge, land on B")
async def two_pad_hop(seed: int):
    if game["now"] is not None:
        raise RuntimeError("a mission is already running here; use one environment process per rollout")
    spec = original_spec(seed)
    g = game["now"] = Env(spec)
    answer = yield prompt(spec)
    r = grade(spec, list(g.actions), claimed_log(answer), clearance=True)
    n = len(r["checks"])
    yield Grade(reward=float(r["pass"]), content=f"{r['status']} after {r['turns']} turns",
                info={k: r[k] for k in ("status", "turns", "apex", "mid_clear", "checks")} | {"actions": g.actions},
                subscores=[SubScore(name="mission", value=float(r["pass"]), weight=1.0,      # all checks must hold
                                    children=[SubScore(name=k, value=float(v), weight=1 / n) for k, v in r["checks"].items()])])
