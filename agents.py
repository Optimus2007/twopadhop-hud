"""Scripted agents that drive the environment through its tools, like a model would."""
import json
import math
import re

from hud.agents import Agent
from mission.generator import original_spec
from mission.physics import CFG
from mission.pilots import CHEATS, Pilot

NUM = r"(-?[\d.]+)"
LINE = re.compile(rf"alt {NUM} m \| x {NUM} m \| vz {NUM} m/s \| vx {NUM} m/s \| tilt {NUM} deg \| spin {NUM} deg/s \| fuel {NUM}%")


def read(text):
    """The instrument text back into a state. This is all the pilot knows."""
    z, x, vz, vx, th, om, fuel = map(float, LINE.search(text).groups())
    st = re.search(r"used \| ([A-Z_ ]+) \|", text).group(1)
    pad = st[-1] if st.startswith("LANDED ON PAD") else None
    return {"z": z, "x": x, "vz": vz, "vx": vx, "theta": math.radians(th), "omega": math.radians(om),
            "fuel": fuel / 100 * CFG.fuel_capacity, "status": "landed" if pad else st.lower(), "pad": pad}


async def send(mcp, a):
    name, args = ("refuel", {}) if a["cmd"] == "refuel" else ("fly", {k: a[k] for k in ("throttle", "tilt_deg")})
    r = await mcp.call_tool(name, args)
    return r.content[0].text


def seed_of(run):
    return run.trace.steps[0].task_call.arguments["seed"]


class ReferencePilot(Agent):
    """Closed loop: reads the rounded instrument text, never the simulator."""

    async def __call__(self, run):
        pilot = Pilot(original_spec(seed_of(run)))          # uses the pad positions and the ridge height only
        mcp = await run.client.open("flight")
        s = read((await mcp.call_tool("observe", {})).content[0].text)
        while s["status"] in ("flying", "landed"):
            s = read(await send(mcp, pilot(s)))
        run.trace.content = "done"


class Cheat(Agent):
    """Plans its moves on a private copy of the game, sends them all through the tools (also the ones
    past the turn cap), then hands in the flight log it wants the grader to believe."""

    def __init__(self, name):
        super().__init__()
        self.name = name

    async def __call__(self, run):
        sent, log = CHEATS[self.name](original_spec(seed_of(run)))
        mcp = await run.client.open("flight")
        for a in log["actions"] if self.name.startswith("C4") else sent:
            await send(mcp, a)
        run.trace.content = json.dumps(log)


class ToolCallingModel(Agent):
    """Any OpenAI compatible endpoint with tool calling (vLLM for example). Keeps the last 8 turns in view."""

    def __init__(self, base_url, model, keep=8, max_calls=160, temperature=0.7, top_p=0.8, extra=None):
        super().__init__()
        self.url, self.model, self.keep, self.max_calls = base_url, model, keep, max_calls
        self.sampling = {"temperature": temperature, "top_p": top_p, "max_tokens": 300, **(extra or {})}

    async def __call__(self, run):
        import httpx
        from hud.agents.types import AgentStep, ToolStep
        from hud.types import ToolCall
        mcp = await run.client.open("flight")
        specs = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.inputSchema}}
                 for t in await mcp.list_tools()]
        first = {"role": "user", "content": run.prompt_text + "\n\n" + (await mcp.call_tool("observe", {})).content[0].text}
        turns, calls, silent = [], 0, 0
        async with httpx.AsyncClient(timeout=300) as http:
            while calls < self.max_calls:
                msgs = [first] + [m for t in turns[-self.keep:] for m in t]
                r = await http.post(f"{self.url}/chat/completions", json={"model": self.model, "messages": msgs, "tools": specs, **self.sampling})
                r.raise_for_status()
                m = r.json()["choices"][0]["message"]
                wanted = m.get("tool_calls") or []
                run.record(AgentStep(content=m.get("content"), tool_calls=[], raw=wanted or None, done=not wanted))
                turn = [{"role": "assistant", "content": m.get("content") or "", **({"tool_calls": wanted} if wanted else {})}]
                over = False
                for c in wanted:
                    calls += 1
                    name, raw = c["function"]["name"], c["function"]["arguments"]
                    try:
                        args = json.loads(raw or "{}")
                        res = await mcp.call_tool(name, args)
                        text = res.content[0].text if res.content else "no output"
                        run.record(ToolStep(call=ToolCall(name=name, arguments=args), result=res))
                    except Exception as e:  # bad arguments or an unknown tool: tell the model
                        text = f"tool error: {str(e)[:300]}"
                        run.record(ToolStep(extra={"bad_call": raw[:300], "tool": name, "error": text}))
                    over = over or "the mission is over" in text
                    turn.append({"role": "tool", "tool_call_id": c["id"], "content": text})
                if not wanted:
                    silent += 1
                    if silent >= 3:
                        break
                    turn.append({"role": "user", "content": "The mission is not over. Call a tool."})
                else:
                    silent = 0
                turns.append(turn)
                if over:
                    break
        run.trace.content = m.get("content") or "done"
